"""Times jax-linear-attention's GDN-2 kernel (Pallas Mosaic GPU, Hopper only) at our training
shapes, for comparison with fla's `chunk_gdn2` on the same GPU (scripts/gdn2_bench_kernel.py).

    python scripts/gdn2_bench_jax.py --label <name> --out <file.json> --npz <check.npz>

Part of the MFU benchmark in documents/notes/gdn2_baseline_plan.md. Runs in its own JAX
environment (jax + jax-linear-attention[cuda]); nothing here imports torch.

Options timed, each forward alone and forward + backward (the gradients of q, k, v, g, b, w):

- `l2in`: q and k normalized inside the op (use_qk_l2norm=True), as our layer calls fla;
- `l2out`: q and k normalized before the call, outside the timing;
- `fusesolve`: l2in with the opt-in fuse_solve=True of the kernel (no faster on H100, its
  authors say).

The inputs follow scripts/gdn2_bench_kernel.py: q, k, v after SiLU, b and w after sigmoid, the
log-decay g = -exp(A_log) softplus(raw + dt_bias) in fp32 from the layer's init. Each call is
timed alone, after a 256 MB write that flushes L2, from dispatch to block_until_ready (median of
--iters, after warm-up); a back-to-back mean over the same number of calls is kept too.

The check: the kernel against the package's token loop (impl="reference", fp32 inputs) at a
small shape; and --npz saves that case's inputs and outputs, which `gdn2_bench_kernel.py
--crosscheck` compares with our own token loop, in fp64: the same function or not.
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback

SHAPES = {  # batch, tokens, heads, key dim, value dim (as scripts/gdn2_bench_kernel.py)
    "h12": (32, 2048, 6, 128, 128),
    "h16": (16, 2048, 8, 128, 128),
    "jla": (8, 2048, 6, 128, 128),
    "tiny": (
        1,
        256,
        1,
        128,
        128,
    ),  # a dry run of this script (--impl chunked, on a CPU)
}
CHECK_SHAPE = (2, 512, 2, 128, 128)
OPTIONS = ("l2in", "l2out", "fusesolve")


def gpu_state():
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return out.stdout.strip() if out.returncode == 0 else out.stderr.strip()
    except Exception as error:  # noqa: BLE001
        return f"nvidia-smi failed: {error}"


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--npz", default=None)
    p.add_argument("--shapes", default="h12,h16,jla")
    p.add_argument("--opts", default=",".join(OPTIONS))
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--impl",
        default="mosaic_gpu",
        help="mosaic_gpu; chunked or reference for a dry run",
    )
    args = p.parse_args()

    import jax
    import jax.numpy as jnp
    import numpy as np

    import jla
    from jla.ops import linear_attention
    from jla.ops.mosaic_gpu.vector_gate_ops import chunked_vector_gate
    from jla.ops.reference import l2norm

    result = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            result = json.load(f)
    for key in ("rows", "failures", "checks"):
        result.setdefault(key, {})
    device = jax.devices()[0]
    result["info"] = {
        "label": args.label,
        "jax": jax.__version__,
        "jla": getattr(jla, "__version__", "?"),
        "device": str(device),
        "compute_capability": getattr(device, "compute_capability", None),
        "argv": sys.argv,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "start_gpu_state": gpu_state(),
    }

    def save():
        with open(args.out + ".tmp", "w") as f:
            json.dump(result, f, indent=1)
        os.replace(args.out + ".tmp", args.out)

    print(json.dumps(result["info"]), flush=True)
    save()

    def inputs(shape, seed):
        batch, tokens, heads, kdim, vdim = shape
        keys = jax.random.split(jax.random.PRNGKey(seed), 9)

        def r(key, *s):
            return jax.random.normal(key, s, dtype=jnp.float32)

        a_log = jnp.log(jax.random.uniform(keys[7], (heads,), minval=1.0, maxval=16.0))
        dt = jnp.exp(
            jax.random.uniform(
                keys[8], (heads * kdim,), minval=math.log(1e-3), maxval=math.log(1e-1)
            )
        )
        dt_bias = dt + jnp.log(-jnp.expm1(-dt))
        raw = (
            (0.5 * r(keys[3], batch, tokens, heads, kdim))
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        g = -jnp.exp(a_log)[:, None] * jax.nn.softplus(
            raw + dt_bias.reshape(heads, kdim)
        )
        x = {
            "q": jax.nn.silu(r(keys[0], batch, tokens, heads, kdim)).astype(
                jnp.bfloat16
            ),
            "k": jax.nn.silu(r(keys[1], batch, tokens, heads, kdim)).astype(
                jnp.bfloat16
            ),
            "v": jax.nn.silu(r(keys[2], batch, tokens, heads, vdim)).astype(
                jnp.bfloat16
            ),
            "g": g.astype(jnp.float32),
            "b": jax.nn.sigmoid(r(keys[4], batch, tokens, heads, kdim)).astype(
                jnp.bfloat16
            ),
            "w": jax.nn.sigmoid(r(keys[5], batch, tokens, heads, vdim)).astype(
                jnp.bfloat16
            ),
            "do": r(keys[6], batch, tokens, heads, vdim).astype(jnp.bfloat16),
        }
        return jax.block_until_ready(x)

    names = ("q", "k", "v", "g", "b", "w")

    def op(option, impl=args.impl):
        """f(q, k, v, g, b, w) -> o, for this option."""
        if option == "fusesolve":

            def f(q, k, v, g, b, w):
                return chunked_vector_gate(
                    q,
                    k,
                    v,
                    g,
                    (b, w),
                    scale=q.shape[-1] ** -0.5,
                    initial_state=None,
                    l2norm=True,
                    fuse_solve=True,
                )[0]

            return f
        l2 = option != "l2out"

        def f(q, k, v, g, b, w):
            return linear_attention(
                "gdn2", q, k, v, g=g, b=b, w=w, impl=impl, use_qk_l2norm=l2
            )[0]

        return f

    def fwd_bwd(f):
        def run(q, k, v, g, b, w, do):
            o, vjp = jax.vjp(f, q, k, v, g, b, w)
            return vjp(do)

        return run

    def rms(a):
        a = np.asarray(a, dtype=np.float64)
        return float(np.sqrt(np.mean(a * a)))

    # The check: the kernel against the package's token loop, at a small shape.
    if "kernel_vs_jla_reference" not in result["checks"]:
        try:
            x = inputs(CHECK_SHAPE, seed=1)
            arrays = [x[n] for n in names]
            f32 = [a.astype(jnp.float32) for a in arrays]
            ref_o, ref_vjp = jax.vjp(op("l2in", impl="reference"), *f32)
            ref_grads = ref_vjp(x["do"].astype(jnp.float32))
            found = {}
            saved = {
                f"in_{n}": np.asarray(a, dtype=np.float32)
                for n, a in zip(names + ("do",), f32 + [x["do"].astype(jnp.float32)])
            }
            saved["ref_o"] = np.asarray(ref_o)
            for n, gr in zip(names, ref_grads):
                saved[f"ref_d{n}"] = np.asarray(gr, dtype=np.float32)
            for option in args.opts.split(","):
                f = op(option)
                if (
                    option == "l2out"
                ):  # the same function: normalize outside, differentiate through it

                    def f(q, k, v, g, b, w, inner=f):
                        return inner(l2norm(q), l2norm(k), v, g, b, w)

                o, vjp = jax.vjp(f, *arrays)
                gr = vjp(x["do"])
                errors = {
                    "out": rms(
                        np.asarray(o, np.float64) - np.asarray(ref_o, np.float64)
                    )
                    / rms(ref_o)
                }
                for n, a, b in zip(names, gr, ref_grads):
                    errors["d" + n] = rms(
                        np.asarray(a, np.float64) - np.asarray(b, np.float64)
                    ) / max(rms(b), 1e-30)
                worst = max(errors, key=errors.get)
                found[option] = {
                    "errors": errors,
                    "worst": worst,
                    "worst_value": errors[worst],
                }
                print(
                    f"check {option:10s} vs jla reference: out {errors['out']:.2e}, worst {errors[worst]:.2e} ({worst})",
                    flush=True,
                )
                saved[f"{option}_o"] = np.asarray(o, dtype=np.float32)
                for n, a in zip(names, gr):
                    saved[f"{option}_d{n}"] = np.asarray(a, dtype=np.float32)
            result["checks"]["kernel_vs_jla_reference"] = found
            if args.npz:
                np.savez(args.npz, **saved)
                result["checks"]["npz"] = args.npz
        except Exception as error:  # noqa: BLE001
            result["checks"]["kernel_vs_jla_reference"] = {"error": repr(error)[:2000]}
            print(f"check: ERROR {error!r}"[:800], flush=True)
            traceback.print_exc()
        save()

    flush_buf = jnp.zeros(64 * 2**20, dtype=jnp.float32)  # 256 MB
    flush = jax.jit(lambda a: a + 1.0)

    def time_calls(fn, call_args, iters):
        times = []
        buf = flush_buf
        for _ in range(iters):
            buf = flush(buf)
            buf.block_until_ready()
            t0 = time.perf_counter()
            out = fn(*call_args)
            jax.block_until_ready(out)
            times.append((time.perf_counter() - t0) * 1000)
            del out
        t0 = time.perf_counter()
        outs = [fn(*call_args) for _ in range(iters)]
        jax.block_until_ready(outs)
        back_to_back = (time.perf_counter() - t0) * 1000 / iters
        del outs
        return times, back_to_back

    def row(option, shape, rnd):
        key = f"{option}|{shape}|r{rnd}"
        if key in result["rows"] or key in result["failures"]:
            return
        try:
            x = inputs(SHAPES[shape], seed=0)
            call = [x[n] for n in names]
            if option == "l2out":
                call[0], call[1] = l2norm(call[0]), l2norm(call[1])
                call = list(jax.block_until_ready(call))
            f = op(option)
            forward = jax.jit(f)
            both = jax.jit(fwd_bwd(f))
            t0 = time.perf_counter()
            jax.block_until_ready(both(*call, x["do"]))
            first = time.perf_counter() - t0
            jax.block_until_ready(forward(*call))
            for _ in range(3):
                jax.block_until_ready(both(*call, x["do"]))
            stats0 = device.memory_stats() or {}
            fb, fb_b2b = time_calls(both, call + [x["do"]], args.iters)
            fw, fw_b2b = time_calls(forward, call, args.iters)
            stats = device.memory_stats() or {}
            o = np.asarray(forward(*call), dtype=np.float32)
            found = {
                "first_call_s": first,
                "fwd_bwd_ms": summary(fb),
                "fwd_bwd_back_to_back_ms": fb_b2b,
                "fwd_ms": summary(fw),
                "fwd_back_to_back_ms": fw_b2b,
                "peak_bytes_in_use": stats.get("peak_bytes_in_use"),
                "bytes_in_use_before": stats0.get("bytes_in_use"),
                "out_rms": rms(o),
                "gpu": gpu_state(),
            }
        except Exception as error:  # noqa: BLE001
            result["failures"][key] = repr(error)[:2000]
            print(f"{key}: ERROR {error!r}"[:800], flush=True)
            traceback.print_exc()
            save()
            return
        result["rows"][key] = found
        print(
            f"{key:24s} fwd+bwd {found['fwd_bwd_ms']['median']:7.3f} ms (p10 {found['fwd_bwd_ms']['p10']:.3f},"
            f" p90 {found['fwd_bwd_ms']['p90']:.3f}; back to back {fb_b2b:.3f})  fwd {found['fwd_ms']['median']:6.3f}"
            f"  first {first:.0f} s  [{found['gpu']}]",
            flush=True,
        )
        save()

    for rnd in range(1, args.rounds + 1):
        for shape in args.shapes.split(","):
            for option in args.opts.split(","):
                row(option, shape, rnd)
    result["info"]["end_gpu_state"] = gpu_state()
    save()
    print("done", flush=True)


if __name__ == "__main__":
    main()
