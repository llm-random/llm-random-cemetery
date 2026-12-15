"""Does fla-core's GDN-2 kernel compute the GDN-2 recurrence on this GPU and this stack?

    PYTHONPATH=~/gdn2_tools/pylib python scripts/gdn2_kernel_probe.py

Step 1 of documents/notes/gdn2_baseline_plan.md. It compares two functions of fla-core:

- `chunk_gdn2`, the chunked Triton kernel that src/core/gdn2.py trains with;
- `naive_recurrent_gdn2`, the same recurrence as a plain PyTorch loop over tokens.

The inputs are drawn as fla's own test draws them: unit-norm q and k, v ~ 0.5 N(0, 1), the
log-decay g = logsigmoid(N(0, 1)) in fp32, both gates ~ U(0, 1). The kernel normalizes q and
k itself (`use_qk_l2norm_in_kernel`), as the layer calls it, so the loop gets them
normalized by the same formula, x / sqrt(|x|^2 + 1e-6). An error is fla's ratio:
RMS(kernel - loop) / RMS(loop), for the output and for the gradient of each input.

The gate passes if the import works, nothing crashes, every fp32 ratio is below 0.005 (the
bound of fla's own test) and every bf16 output ratio is below 0.02. The last line says which
it was, and so does the exit code: 0 passed, 1 failed.

The comparisons come first and run at the same time, one process per shape and dtype: each
compiles the kernel for its own case, which takes minutes on one CPU core.

Then it times the kernel at the model's shapes, one process after another: the first call,
which compiles and tunes every kernel variant, and a steady forward + backward. The h12 shape
runs twice on one Triton cache. The first run finds it empty, as every training job does
(main.py's isolate_triton_cache), and the second finds its compiled kernels, so the difference
is the cost of compiling. The other shapes compile their own: the number of heads is a
compile-time constant of these kernels.

Triton's caches are temporary folders on the node's own disk; its default, under $HOME, is NFS
on entropy. `--compare-only` and `--timing-only` run one half. Needs torch and fla, nothing
else of ours.
"""

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import torch

FP32_BOUND = 0.005
BF16_OUTPUT_BOUND = 0.02
L2_EPS = 1e-6  # the kernel's own
NAMES = ("q", "k", "v", "g", "b", "w")

# [batch, tokens, heads, head dim]; 200 tokens is not a multiple of the kernel's chunk, 64.
COMPARED = ((2, 2048, 6, 128), (1, 200, 2, 128), (2, 64, 2, 32))
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
TIMED = {
    "h12": (32, 2048, 6, 128),
    "h16": (32, 2048, 8, 128),
    "h20": (16, 2048, 10, 128),
}
TIMING_ORDER = ("h12", "h12", "h16", "h20")
DEVICE = "cuda"
SELF = [sys.executable, os.path.abspath(__file__)]


def record(kind, **fields):
    """One JSON line per fact, so a job that dies keeps what it had measured."""
    print(json.dumps({"kind": kind, **fields}), flush=True)


def environment():
    import einops
    import triton

    import fla
    import fla.utils as utils

    index = torch.cuda.current_device()
    record(
        "environment",
        torch=torch.__version__,
        triton=triton.__version__,
        fla=fla.__version__,
        einops=einops.__version__,
        fla_path=os.path.dirname(fla.__file__),
        gpu=torch.cuda.get_device_name(index),
        capability=list(torch.cuda.get_device_capability(index)),
        transformers_loaded="transformers" in sys.modules,
        hopper=utils.IS_NVIDIA_HOPPER,
        tf32=utils.IS_TF32_SUPPORTED,
        bf16x3=utils.IS_BF16X3_SUPPORTED,
        gather=utils.IS_GATHER_SUPPORTED,
        tma=utils.IS_TMA_SUPPORTED,
    )


def import_without_transformers():
    """fla-core declares no transformers; check that its kernel needs none either."""
    code = (
        "import sys; sys.modules['transformers'] = None; import fla.ops.gdn2; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    ok = result.returncode == 0 and result.stdout.strip().endswith("ok")
    record(
        "import_without_transformers",
        ok=ok,
        stderr=[] if ok else result.stderr.strip().splitlines()[-5:],
    )
    return ok


def draw(shape, dtype, seed):
    """The six inputs, as fla's tests/ops/test_gdn2.py draws them. g stays in fp32, as the
    layer passes it."""
    batch, tokens, heads, dim = shape
    generator = torch.Generator(DEVICE).manual_seed(seed)

    def normal():
        return torch.randn(shape, generator=generator, device=DEVICE)

    def uniform():
        return torch.rand(shape, generator=generator, device=DEVICE)

    unit = torch.nn.functional.normalize
    return {
        "q": unit(normal(), dim=-1).to(dtype),
        "k": unit(normal(), dim=-1).to(dtype),
        "v": (0.5 * normal()).to(dtype),
        "g": torch.nn.functional.logsigmoid(normal()),
        "b": uniform().to(dtype),
        "w": uniform().to(dtype),
    }


def leaves(inputs, dtype=None):
    """Copies that collect gradients; `dtype` casts all but g, which is fp32 already."""
    return {
        name: x.detach().to(dtype or x.dtype).clone().requires_grad_(True)
        for name, x in inputs.items()
    }


def loop(x):
    from fla.ops.gdn2 import naive_recurrent_gdn2

    def unit(y):
        return y / (y.square().sum(-1, keepdim=True) + L2_EPS).sqrt()

    out, _ = naive_recurrent_gdn2(
        unit(x["q"]), unit(x["k"]), x["v"], x["g"], x["b"], x["w"]
    )
    return out


def kernel(x):
    from fla.ops.gdn2 import chunk_gdn2

    out, _ = chunk_gdn2(*(x[name] for name in NAMES), use_qk_l2norm_in_kernel=True)
    return out


def run(fn, x, cotangent):
    """Forward and backward; the output and the six gradients."""
    out = fn(x)
    (out.float() * cotangent).sum().backward()
    return {"output": out.detach(), **{f"d{name}": x[name].grad for name in NAMES}}


def cotangent_like(shape, seed):
    generator = torch.Generator(DEVICE).manual_seed(seed)
    return torch.randn(shape, generator=generator, device=DEVICE)


def compare(shape, dtype, autocast=False, seed=0):
    from fla.utils import get_err_ratio

    begin = time.perf_counter()
    inputs = draw(shape, dtype, seed)
    cotangent = cotangent_like(shape, seed + 1)
    # The loop computes in fp32 from the same (already rounded) values, so a ratio is the
    # kernel's error alone.
    expected = run(loop, leaves(inputs, torch.float32), cotangent)
    # The loop kept a state per token, gigabytes of them. The other cases, which run at the
    # same time, need that memory.
    torch.cuda.empty_cache()
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=autocast):
        actual = run(kernel, leaves(inputs), cotangent)
        again = run(kernel, leaves(inputs), cotangent)
    ratios = {
        name: get_err_ratio(expected[name].float(), actual[name].float())
        for name in expected
    }
    finite = all(bool(torch.isfinite(t).all()) for t in actual.values())
    if dtype == torch.float32:
        passed = finite and max(ratios.values()) < FP32_BOUND
    else:
        passed = finite and ratios["output"] < BF16_OUTPUT_BOUND
    record(
        "compare",
        shape=list(shape),
        dtype=str(dtype).removeprefix("torch."),
        autocast=autocast,
        ratios={name: round(value, 6) for name, value in ratios.items()},
        largest_gradient_ratio=round(
            max(value for name, value in ratios.items() if name != "output"), 6
        ),
        finite=finite,
        output_dtype=str(actual["output"].dtype).removeprefix("torch."),
        repeats_bitwise=all(torch.equal(actual[n], again[n]) for n in actual),
        wall_s=round(time.perf_counter() - begin, 1),
        passed=passed,
    )
    return passed


def compare_one(position, dtype_name):
    """One process's share. The first shape's bf16 process repeats it under autocast, which
    needs no kernel that it has not compiled."""
    shape, dtype = COMPARED[position], DTYPES[dtype_name]
    passed = compare(shape, dtype)
    if position == 0 and dtype == torch.bfloat16:
        passed = compare(shape, dtype, autocast=True) and passed
    return passed


def comparisons():
    """Every shape and dtype at the same time, a process each. Returns name -> passed."""
    children = {
        f"{list(shape)} {dtype_name}": subprocess.Popen(
            [*SELF, "--compare-one", str(position), dtype_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for position, shape in enumerate(COMPARED)
        for dtype_name in DTYPES
    }
    results = {}
    for name, child in children.items():
        stdout, stderr = child.communicate()
        print(stdout, end="", flush=True)
        results[name] = child.returncode == 0
        if child.returncode:
            record(
                "compare_failed",
                case=name,
                exit=child.returncode,
                stderr=stderr.strip().splitlines()[-15:],
            )
    return results


def time_shape(label, repeats=20):
    """One process's share: the first forward + backward, then the steady state."""
    shape = TIMED[label]
    started = time.perf_counter()
    import fla.ops.gdn2  # noqa: F401  (its cost belongs to the first call)

    imported = time.perf_counter()
    x = leaves(draw(shape, torch.bfloat16, seed=0))
    cotangent = cotangent_like(shape, seed=1).to(torch.bfloat16)
    torch.cuda.synchronize()

    def call():
        for leaf in x.values():
            leaf.grad = None
        begin = time.perf_counter()
        out = kernel(x)
        torch.cuda.synchronize()
        middle = time.perf_counter()
        out.backward(cotangent)
        torch.cuda.synchronize()
        end = time.perf_counter()
        return out.detach(), middle - begin, end - middle

    _, first_forward, first_backward = call()
    out_1, _, _ = call()
    grads_1 = {name: leaf.grad.clone() for name, leaf in x.items()}
    out_2, _, _ = call()
    bitwise = torch.equal(out_1, out_2) and all(
        torch.equal(grads_1[name], leaf.grad) for name, leaf in x.items()
    )
    del out_1, out_2, grads_1

    held = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = [sum(call()[1:]) for _ in range(repeats)]
    record(
        "timing",
        label=label,
        shape=list(shape),
        import_s=round(imported - started, 1),
        first_forward_s=round(first_forward, 1),
        first_backward_s=round(first_backward, 1),
        first_call_s=round(first_forward + first_backward, 1),
        median_ms=round(1000 * statistics.median(times), 2),
        peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
        held_before_gb=round(held / 1e9, 2),
        repeats_bitwise=bitwise,
    )


def timings():
    """One process after another, on one Triton cache. Returns whether all of them ran."""
    ok, compiled = True, set()
    for label in TIMING_ORDER:
        begin = time.perf_counter()
        result = subprocess.run(
            [*SELF, "--time-one", label], capture_output=True, text=True
        )
        print(result.stdout, end="", flush=True)
        if result.returncode:
            ok = False
            record(
                "timing_failed",
                label=label,
                exit=result.returncode,
                stderr=result.stderr.strip().splitlines()[-15:],
            )
        record(
            "timing_process",
            label=label,
            kernels_on_disk=label in compiled,
            wall_s=round(time.perf_counter() - begin, 1),
        )
        compiled.add(label)
    return ok


@contextlib.contextmanager
def empty_triton_cache():
    """A new Triton cache on the node's own disk, for the processes started inside."""
    with tempfile.TemporaryDirectory(prefix="gdn2_probe_triton_") as folder:
        os.environ["TRITON_CACHE_DIR"] = folder
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    # What the processes it starts are called with.
    parser.add_argument("--compare-one", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--time-one", choices=list(TIMED), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compare_one:
        position, dtype_name = args.compare_one
        return 0 if compare_one(int(position), dtype_name) else 1
    if args.time_one:
        time_shape(args.time_one)
        return 0

    results = {"import": import_without_transformers()}
    environment()
    if not args.timing_only:
        with empty_triton_cache():
            results.update(comparisons())
    if not args.compare_only:
        with empty_triton_cache():
            results["timing"] = timings()
    passed = all(results.values())
    record("gate", passed=passed, results=results)
    print("GATE PASSED" if passed else "GATE FAILED", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
