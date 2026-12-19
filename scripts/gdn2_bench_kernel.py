"""Times fla's chunked GDN-2 kernel (`chunk_gdn2`) with each of its options, at our training shapes.

    PYTHONPATH=<fla folder> python scripts/gdn2_bench_kernel.py --tree . --label <name> --out <file.json>

Part of the MFU benchmark in documents/notes/gdn2_baseline_plan.md. One process measures one
environment: a torch/Triton build, an fla folder on PYTHONPATH and the FLA_* switches it was
started with. The options it compares:

- the four that keep the math, alone and in every combination (16 sets):
  `l2out` q and k normalized before the call instead of inside it (timed without that
  normalization, which the compiled layer fuses into its convolution);
  `gate_in` the decay -exp(A_log) softplus(raw + dt_bias) computed inside the kernel, from the
  layer's raw W_f2 W_f1 x, instead of handed over as an fp32 tensor;
  `norecomp` fla's disable_recompute: the forward keeps what the backward would recompute;
  `vfirst` fla's state_v_first: the state stored as [V, K];
- two that change it: `safe` (fla's safe_gate, which needs every log-decay in [-5, 0), so g is
  clamped at -5) and `safe+gate_in+bounded` (fla's bounded gate, lower_bound * sigmoid(...),
  a different gate function).

First every option is checked against the token loop of src/core/gdn2.py, in fp64, on a small
case (fp32 and bf16 inputs; bounds 0.005 and 0.02, the probe's), through the layer's own inputs,
so every set reports the gradients of A_log and dt_bias too; those two, sums over many tokens,
may be at most twice today's path's error (see `check`). Then each is timed at h12's
shape: forward alone (with autograd recording, as in training) and forward + backward, CUDA
events around every call, L2 flushed before each, the median of --iters calls; the kernel time
summed from the profiler and the number of GPU kernels per call; the peak memory. The fastest
math-keeping set that passed is also timed at h16's shape and at the shape jax-linear-attention
published. A second round repeats every timing in the same process. The JSON is rewritten
after every measurement, so --resume continues after a crash.

Each shape is timed with the configs fla's autotuner picks at that shape, as a training process
tunes at its first step: the configs tuned so far are forgotten after the checks and before each
shape (round 2 gets round 1's back, so the two rounds differ only in timing). Several of fla's
tuning keys leave out batch, length and heads (`chunk_gdn2_bwd_kernel_wy_dqkg`'s is BT, K, V and
STATE_V_FIRST), so without this the small check case would pick the configs h12 is timed with.
For the same reason fla's on-disk cache of tuning results (Triton >= 3.4) is off
(FLA_CACHE_RESULTS=0). Every row records the config each tuned kernel ran with.

`--crosscheck <npz>` instead compares the outputs that scripts/gdn2_bench_jax.py saved with our
token loop, in fp64 on the same inputs, and stops.

`--drop8 ours` takes out the 8-warp variants of the two state kernels, as src/core/gdn2.py does
(Triton 3.3.1 cannot compile them for bf16 on an H100); `--drop8 all` takes the 8-warp variants
out of every tuned kernel on GDN-2's path, the fallback when an option needs more.
"""

import argparse
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback

import torch
import torch.nn.functional as F

os.environ["FLA_CACHE_RESULTS"] = "0"  # read when fla is imported; see the docstring

SHAPES = {  # batch, tokens, heads, key dim, value dim
    "h12": (32, 2048, 6, 128, 128),  # one H100, micro-batch 32
    "h16": (16, 2048, 8, 128, 128),  # four H100s, micro-batch 16 per GPU
    "jla": (8, 2048, 6, 128, 128),  # jax-linear-attention's published GDN-2 shape
}
CHECK_SHAPE = (2, 512, 2, 128, 128)
FLAGS = ("l2out", "gate_in", "norecomp", "vfirst")
EXTRA = ("safe", "safe+gate_in+bounded")
CHANGES_MATH = {"safe", "bounded"}
FP32_BOUND, BF16_BOUND = 0.005, 0.02
SUMS_BOUND = 0.02  # the base set's own gradients of A_log and dt_bias (see `check`)
L2_EPS = 1e-6
SAFE_FLOOR = -5.0
OURS_8 = (
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
)
PATH_MODULES = (
    "fla.ops.gdn2",
    "fla.ops.common",
    "fla.ops.gla",
    "fla.ops.kda",
    "fla.ops.utils",
    "fla.modules.norm",
)


def parse(name):
    return frozenset() if name == "base" else frozenset(name.split("+"))


def label(flags):
    order = FLAGS + ("safe", "bounded")
    return "+".join(f for f in order if f in flags) or "base"


def all_sets():
    sets = [
        frozenset(c)
        for n in range(len(FLAGS) + 1)
        for c in itertools.combinations(FLAGS, n)
    ]
    return sets + [parse(e) for e in EXTRA]


def unit(x):
    xf = x.float()
    return (xf / (xf.square().sum(-1, keepdim=True) + L2_EPS).sqrt()).to(x.dtype)


def make_inputs(shape, dtype, seed=0):
    """As the layer makes them: q, k, v after SiLU, b and w after sigmoid, the decay's raw
    input W_f2 W_f1 x, and the layer's init of A_log and dt_bias."""
    batch, tokens, heads, kdim, vdim = shape
    gen = torch.Generator("cuda").manual_seed(seed)

    def r(*s):
        return torch.randn(*s, device="cuda", generator=gen)

    x = {
        "q": F.silu(r(batch, tokens, heads, kdim)).to(dtype),
        "k": F.silu(r(batch, tokens, heads, kdim)).to(dtype),
        "v": F.silu(r(batch, tokens, heads, vdim)).to(dtype),
        "raw": (0.5 * r(batch, tokens, heads, kdim)).to(dtype),
        "b": torch.sigmoid(r(batch, tokens, heads, kdim)).to(dtype),
        "w": torch.sigmoid(r(batch, tokens, heads, vdim)).to(dtype),
        "do": r(batch, tokens, heads, vdim).to(dtype),
    }
    x["A_log"] = torch.empty(heads, device="cuda").uniform_(1, 16, generator=gen).log()
    dt = (
        torch.empty(heads * kdim, device="cuda")
        .uniform_(math.log(1e-3), math.log(1e-1), generator=gen)
        .exp()
    )
    x["dt_bias"] = dt + torch.log(-torch.expm1(-dt))
    return x


def decay(raw, A_log, dt_bias, floor=None):
    heads, kdim = raw.shape[-2:]
    g = -A_log.exp()[:, None] * F.softplus(raw.float() + dt_bias.view(heads, kdim))
    return g.clamp(min=floor) if floor is not None else g


def build(flags, x, kernel, check_mode):
    """(fn, leaves, kwargs): fn() runs the kernel with these options on these inputs.

    check_mode=False, for timing the kernel alone: q, k (normalized already, for `l2out`) and the
    decay are leaves. check_mode=True: the leaves are what the layer differentiates, q and k before
    their normalization and the decay's raw input, A_log and dt_bias, with the layer's decay
    computed inside fn (unless the kernel computes it, `gate_in`). So every set reports the same
    gradients, those of A_log and dt_bias included."""
    leaves = {}

    def leaf(name, t):
        leaves[name] = t.detach().clone().requires_grad_(True)
        return leaves[name]

    kwargs = {}
    q, k = leaf("q", x["q"]), leaf("k", x["k"])
    if "l2out" in flags and not check_mode:
        q, k = leaf("q", unit(x["q"])), leaf("k", unit(x["k"]))
    if "l2out" not in flags:
        kwargs["use_qk_l2norm_in_kernel"] = True
    v, b, w = leaf("v", x["v"]), leaf("b", x["b"]), leaf("w", x["w"])
    floor = SAFE_FLOOR if "safe" in flags else None
    make_g = None
    if "gate_in" in flags:
        g = leaf("raw", x["raw"])
        kwargs.update(
            use_gate_in_kernel=True,
            A_log=leaf("A_log", x["A_log"]),
            dt_bias=leaf("dt_bias", x["dt_bias"]),
        )
        if "bounded" in flags:
            kwargs["lower_bound"] = SAFE_FLOOR
    elif check_mode:
        raw, A_log, dt_bias = (
            leaf("raw", x["raw"]),
            leaf("A_log", x["A_log"]),
            leaf("dt_bias", x["dt_bias"]),
        )

        def make_g():
            return decay(raw, A_log, dt_bias, floor)

    else:
        g = leaf("g", decay(x["raw"], x["A_log"], x["dt_bias"], floor))
    if "safe" in flags:
        kwargs["safe_gate"] = True
    if "norecomp" in flags:
        kwargs["disable_recompute"] = True
    if "vfirst" in flags:
        kwargs["state_v_first"] = True

    def fn():
        qq, kk = (unit(q), unit(k)) if ("l2out" in flags and check_mode) else (q, k)
        return kernel(qq, kk, v, make_g() if make_g else g, b, w, **kwargs)[0]

    return fn, leaves, kwargs


def reference(flags, leaves, gdn2_reference):
    """The same function through our token loop, in fp64, from the same leaves (check mode). It
    normalizes q and k itself; the decay is the layer's _log_decay."""
    d = {n: t.detach().double().requires_grad_(True) for n, t in leaves.items()}
    g = -d["A_log"].exp()[:, None] * F.softplus(
        d["raw"] + d["dt_bias"].view(*d["raw"].shape[-2:])
    )
    if "safe" in flags:
        g = g.clamp(min=SAFE_FLOOR)
    return gdn2_reference(d["q"], d["k"], d["v"], g, d["b"], d["w"]), d


def rms(t):
    return t.double().square().mean().sqrt().item()


# Sums over many tokens: their error ratio grows with the cancellation in the sum, on any path.
# They are judged against today's path (the `base` set) instead of the fixed bound.
REDUCTIONS = ("dA_log", "ddt_bias")


def check(flags, kernel, gdn2_reference, base=None):
    """Error ratios of the output and every gradient against the fp64 token loop, for fp32 and
    bf16 inputs. Passed: the fp32 output and every per-element gradient within 0.005, the bf16
    output within 0.02, and the fp32 gradients of A_log and dt_bias at most twice the base set's
    (within 0.02 for the base set itself: today's path is the yardstick for these two sums over
    every token, 3e-3 on an H100 and 7e-3 on an RTX 4090 in the dry runs)."""
    found = {}
    for dtype in (torch.float32, torch.bfloat16):
        x = make_inputs(CHECK_SHAPE, dtype, seed=1)
        fn, leaves, _ = build(flags, x, kernel, check_mode=True)
        out = fn()
        out.backward(x["do"])
        ref, d = reference(flags, leaves, gdn2_reference)
        ref.backward(x["do"].double())
        errors = {"out": rms(out.double() - ref) / rms(ref)}
        for name, t in leaves.items():
            errors["d" + name] = rms(t.grad.double() - d[name].grad) / max(
                rms(d[name].grad), 1e-30
            )
        worst = max(errors, key=errors.get)
        found[str(dtype).split(".")[-1]] = {
            "errors": errors,
            "worst": worst,
            "worst_value": errors[worst],
        }
    fp32 = found["float32"]["errors"]
    elementwise = max(v for n, v in fp32.items() if n not in REDUCTIONS)
    sums_ok = all(
        (
            fp32[n] <= max(FP32_BOUND, 2 * base["float32"]["errors"][n])
            if base
            else fp32[n] <= SUMS_BOUND
        )
        for n in REDUCTIONS
    )
    found["passed"] = (
        elementwise <= FP32_BOUND
        and sums_ok
        and found["bfloat16"]["errors"]["out"] <= BF16_BOUND
    )
    return found


def gpu_state():
    for field in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                    + field,
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if out.returncode == 0:
                return out.stdout.strip()
        except Exception as error:  # noqa: BLE001
            return f"nvidia-smi failed: {error}"
    return "nvidia-smi failed"


def summary(times):
    times = sorted(times)
    n = len(times)
    return {
        "median": statistics.median(times),
        "p10": times[n // 10],
        "p90": times[(9 * n) // 10],
        "min": times[0],
        "mean": statistics.fmean(times),
        "n": n,
    }


def time_calls(fn, leaves, do, iters, backward, flush):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        for t in leaves.values():
            t.grad = None
        flush.zero_()
        starts[i].record()
        out = fn()
        if backward:
            out.backward(do)
        ends[i].record()
        del out
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def profile_calls(fn, leaves, do, calls=5):
    """GPU time summed over every kernel (and memset/memcpy) of one forward + backward, and
    how many there are: the part of the wall time that is not launch gaps."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            for t in leaves.values():
                t.grad = None
            out = fn()
            out.backward(do)
            del out
        torch.cuda.synchronize()
    total_us, count, names = 0.0, 0, {}
    for event in prof.events():
        if str(getattr(event, "device_type", "")).endswith("CUDA"):
            us = event.time_range.elapsed_us()
            total_us += us
            count += 1
            names[event.name] = names.get(event.name, 0.0) + us
    top = sorted(names.items(), key=lambda kv: -kv[1])[:25]
    return {
        "kernel_ms": total_us / calls / 1000,
        "kernels_per_call": count / calls,
        "top": [(n[:100], round(us / calls / 1000, 4)) for n, us in top],
    }


def measure(flags, shape, kernel, iters, flush):
    x = make_inputs(SHAPES[shape], torch.bfloat16)
    fn, leaves, _ = build(flags, x, kernel, check_mode=False)
    do = x["do"]
    t0 = time.perf_counter()
    out = fn()
    out.backward(do)
    torch.cuda.synchronize()
    first = time.perf_counter() - t0
    for _ in range(3):
        time_calls(fn, leaves, do, 1, True, flush)
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    both = time_calls(fn, leaves, do, iters, True, flush)
    peak = (torch.cuda.max_memory_allocated() - base_mem) / 2**30
    forward = time_calls(fn, leaves, do, iters, False, flush)
    try:
        prof = profile_calls(fn, leaves, do)
    except Exception as error:  # noqa: BLE001
        prof = {"error": repr(error)}
    with torch.no_grad():
        o = fn().float()
    return {
        "first_call_s": first,
        "fwd_bwd_ms": summary(both),
        "fwd_ms": summary(forward),
        "peak_extra_gib": peak,
        "profile": prof,
        "gpu": gpu_state(),
        "out_rms": rms(o),
    }, o


def drop_8_warps(which):
    """Take num_warps == 8 out of the tuned kernels; returns what changed."""
    import importlib
    import pkgutil

    from triton.runtime.autotuner import Autotuner, Heuristics

    def tuner(obj):
        while isinstance(obj, Heuristics):
            obj = obj.fn
        return obj if isinstance(obj, Autotuner) else None

    changed = {}
    if which == "ours":
        import fla.ops.common.chunk_delta_h as state_kernels

        targets = [(f"chunk_delta_h.{n}", getattr(state_kernels, n)) for n in OURS_8]
    else:
        targets = []
        for root in PATH_MODULES:
            package = importlib.import_module(root)
            names = [root] + [
                f"{root}.{m.name}"
                for m in pkgutil.walk_packages(package.__path__)
                if "ascend" not in m.name and "backends" not in m.name
            ]
            for name in names:
                try:
                    module = importlib.import_module(name)
                except Exception:  # noqa: BLE001
                    continue
                targets += [(f"{name}.{a}", getattr(module, a)) for a in dir(module)]
    seen = set()
    for name, obj in targets:
        t = tuner(obj)
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        before = len(t.configs)
        kept = [c for c in t.configs if c.num_warps != 8]
        if kept and len(kept) != before:
            t.configs = kept
            changed[name] = (before, len(kept))
    return changed


def count_variants():
    """Tuned kernels on GDN-2's path and how many variants each tries."""
    from triton.runtime.autotuner import Autotuner, Heuristics

    counts = {}
    for name, module in list(sys.modules.items()):
        if not name.startswith(PATH_MODULES) or "ascend" in name:
            continue
        for attr in dir(module):
            obj = getattr(module, attr, None)
            while isinstance(obj, Heuristics):
                obj = obj.fn
            if isinstance(obj, Autotuner):
                counts[f"{name}.{attr}"] = len(obj.configs)
    return counts


def fla_tuners():
    """Every autotuned Triton kernel of fla's loaded so far, by module and name."""
    from triton.runtime.autotuner import Autotuner, Heuristics

    found, seen = {}, set()
    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith("fla."):
            continue
        for attr, obj in list(vars(module).items()):
            while isinstance(obj, Heuristics):
                obj = obj.fn
            if isinstance(obj, Autotuner) and id(obj) not in seen:
                seen.add(id(obj))
                found[f"{name[4:]}.{attr}"] = obj
    return found


def retune(saved=None):
    """Forget every config fla's autotuner has picked in this process, so each kernel tunes again
    at its next call's shape; given what tuned_configs() returned, put exactly those back.
    """
    try:
        for name, tuner in fla_tuners().items():
            tuner.cache.clear()
            if saved and name in saved:
                tuner.cache.update(saved[name])
    except Exception as error:  # noqa: BLE001  (never stop a run over this)
        print(f"retune failed: {error!r}", flush=True)


def tuned_configs():
    try:
        return {
            name: dict(tuner.cache)
            for name, tuner in fla_tuners().items()
            if tuner.cache
        }
    except Exception as error:  # noqa: BLE001
        print(f"tuned_configs failed: {error!r}", flush=True)
        return {}


def autotune_record(tunings):
    """For a row: the config each tuned kernel runs with, per tuning key. Into `tunings`: each
    kernel's last tuning, every config's time (ms at the 0.5, 0.2 and 0.8 quantiles), once each.
    """
    state = {}
    for name, tuner in fla_tuners().items():
        if not tuner.cache:
            continue
        state[name] = {str(key): str(config) for key, config in tuner.cache.items()}
        timings = getattr(tuner, "configs_timings", None)
        if timings:
            last = {
                str(config): [
                    round(float(v), 5)
                    for v in (t if isinstance(t, (list, tuple)) else [t])
                ]
                for config, t in timings.items()
            }
            known = tunings.setdefault(name, [])
            if last not in known:
                known.append(last)
    return state


def file_md5(path):
    import hashlib

    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def crosscheck(path, gdn2_reference, out):
    """jax-linear-attention's outputs (scripts/gdn2_bench_jax.py --npz) against our token loop
    in fp64 on the same inputs: is it the same function?"""
    import numpy as np

    saved = np.load(path)
    names = ("q", "k", "v", "g", "b", "w")
    leaves = {
        n: torch.from_numpy(saved[f"in_{n}"]).double().requires_grad_(True)
        for n in names
    }
    o = gdn2_reference(*(leaves[n] for n in names))
    o.backward(torch.from_numpy(saved["in_do"]).double())
    found = {}
    for prefix in sorted({k.split("_")[0] for k in saved.files} - {"in"}):
        errors = {
            "out": rms(torch.from_numpy(saved[f"{prefix}_o"]).double() - o.detach())
            / rms(o.detach())
        }
        for n in names:
            truth = leaves[n].grad
            errors["d" + n] = rms(
                torch.from_numpy(saved[f"{prefix}_d{n}"]).double() - truth
            ) / max(rms(truth), 1e-30)
        worst = max(errors, key=errors.get)
        found[prefix] = {"errors": errors, "worst": worst, "worst_value": errors[worst]}
        print(
            f"crosscheck {prefix:10s} vs our token loop (fp64): out {errors['out']:.2e}, worst {errors[worst]:.2e} ({worst})",
            flush=True,
        )
    with open(out, "w") as f:
        json.dump({"npz": path, "vs_our_loop": found}, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tree",
        required=True,
        help="a checkout: src/core/gdn2.py's loop is the oracle",
    )
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--opts",
        default="all",
        help="'all', or a comma list such as base,gate_in+norecomp",
    )
    p.add_argument("--shapes", default="h12,h16,jla")
    p.add_argument("--drop8", choices=("none", "ours", "all"), default="none")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--no-check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--crosscheck",
        default=None,
        help="an .npz of scripts/gdn2_bench_jax.py: compare, then stop",
    )
    args = p.parse_args()

    sys.path.insert(0, args.tree)
    from src.core.gdn2 import gdn2_reference

    if args.crosscheck:
        crosscheck(args.crosscheck, gdn2_reference, args.out)
        return

    import fla
    import triton
    from fla.ops.gdn2 import chunk_gdn2

    result = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            result = json.load(f)
    result.setdefault("rows", {})
    result.setdefault("checks", {})
    result.setdefault("failures", {})
    pending = result.pop(
        "pending", None
    )  # the last run died inside it: do not try it again
    if pending and pending.startswith("check:"):
        result["checks"][pending[6:]] = {
            "passed": False,
            "error": "the process died during this check",
        }
    elif pending:
        result["failures"][
            pending
        ] = "the process died during this row (a crash or the time limit)"
    result["info"] = {
        "label": args.label,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "fla": fla.__version__,
        "fla_path": os.path.dirname(fla.__file__),
        "gpu": torch.cuda.get_device_name(),
        "switches": {k: v for k, v in os.environ.items() if k.startswith("FLA_")},
        "drop8": args.drop8,
        "argv": sys.argv,
        "script_md5": file_md5(__file__),
        "tuning": "per shape",
        "start_gpu_state": gpu_state(),
    }

    def save():
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(result, f, indent=1)
        os.replace(tmp, args.out)

    print(json.dumps(result["info"]), flush=True)
    if args.drop8 != "none":
        result["info"]["dropped"] = drop_8_warps(args.drop8)
        print("dropped 8-warp variants:", result["info"]["dropped"], flush=True)
    save()

    sets = (
        all_sets() if args.opts == "all" else [parse(o) for o in args.opts.split(",")]
    )
    shapes = args.shapes.split(",")
    flush = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")

    if not args.no_check:
        for flags in sets:
            name = label(flags)
            if name in result["checks"]:
                continue
            if "bounded" in flags:
                result["checks"][name] = {
                    "passed": None,
                    "note": "a different gate function: not checked",
                }
                continue
            result["pending"] = "check:" + name
            save()
            try:
                base = result["checks"].get("base")
                result["checks"][name] = check(
                    flags,
                    chunk_gdn2,
                    gdn2_reference,
                    base if base and "float32" in base else None,
                )
                c = result["checks"][name]
                print(
                    f"check {name:28s} fp32 worst {c['float32']['worst_value']:.2e} ({c['float32']['worst']})"
                    f"  bf16 out {c['bfloat16']['errors']['out']:.2e} worst {c['bfloat16']['worst_value']:.2e}"
                    f" ({c['bfloat16']['worst']})  {'PASS' if c['passed'] else 'FAIL'}",
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001
                result["checks"][name] = {"passed": False, "error": repr(error)}
                print(f"check {name}: ERROR {error!r}", flush=True)
                traceback.print_exc()
            result.pop("pending", None)
            save()

    def row(flags, shape, rnd):
        key = f"{label(flags)}|{shape}|r{rnd}"
        if key in result["rows"] or key in result["failures"]:
            return result["rows"].get(key)
        result["pending"] = key
        save()
        try:
            found, o = measure(flags, shape, chunk_gdn2, args.iters, flush)
        except Exception as error:  # noqa: BLE001
            result["failures"][key] = repr(error)[:2000]
            result.pop("pending", None)
            print(f"{key}: ERROR {error!r}"[:800], flush=True)
            traceback.print_exc()
            save()
            return None
        if shape not in base_out and not flags:
            base_out[shape] = o
        if shape in base_out:
            found["out_vs_base"] = rms(o - base_out[shape]) / rms(base_out[shape])
        found["tuning"] = (
            "per shape"  # rows without it: tuned at the check case (before 12-19 04:40)
        )
        try:
            found["autotune"] = autotune_record(result.setdefault("tunings", {}))
        except Exception as error:  # noqa: BLE001
            found["autotune"] = {"error": repr(error)[:300]}
        result["rows"][key] = found
        result.pop("pending", None)
        fb, fw, pr = found["fwd_bwd_ms"], found["fwd_ms"], found["profile"]
        print(
            f"{key:40s} fwd+bwd {fb['median']:7.3f} ms (p10 {fb['p10']:.3f}, p90 {fb['p90']:.3f})"
            f"  fwd {fw['median']:6.3f}  kernels {pr.get('kernel_ms', float('nan')):6.3f} ms"
            f" in {pr.get('kernels_per_call', float('nan')):.0f}  peak +{found['peak_extra_gib']:.2f} GiB"
            f"  first {found['first_call_s']:.0f} s  vs base {found.get('out_vs_base', float('nan')):.1e}"
            f"  [{found['gpu']}]",
            flush=True,
        )
        save()
        del o
        return found

    base_out = {}
    tuned = {}  # shape -> the configs round 1 tuned at it, put back for round 2

    for rnd in range(1, args.rounds + 1):
        first_shape = shapes[0]
        retune(tuned.get(first_shape))
        for flags in sets:
            row(flags, first_shape, rnd)
        tuned.setdefault(first_shape, tuned_configs())
        keeping = [
            f
            for f in sets
            if not (f & CHANGES_MATH)
            and result["checks"].get(label(f), {}).get("passed", args.no_check)
            and f"{label(f)}|{first_shape}|r1" in result["rows"]
        ]
        best = min(
            keeping,
            key=lambda f: result["rows"][f"{label(f)}|{first_shape}|r1"]["fwd_bwd_ms"][
                "median"
            ],
            default=frozenset(),
        )
        result["best"] = label(best)
        print(
            f"fastest set that keeps the math at {first_shape}: {label(best)}",
            flush=True,
        )
        for shape in shapes[1:]:
            retune(tuned.get(shape))
            for flags in dict.fromkeys([frozenset(), best]):
                row(flags, shape, rnd)
            tuned.setdefault(shape, tuned_configs())

    result["variants"] = count_variants()
    result["info"]["end_gpu_state"] = gpu_state()
    save()
    print("done", flush=True)


if __name__ == "__main__":
    main()
