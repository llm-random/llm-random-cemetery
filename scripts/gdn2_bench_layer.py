"""Times one GDN-2 layer, forward + backward, compiled, bf16 autocast, at the training shapes, with
each way of running it; and dense v3's layer next to it.

    PYTHONPATH=<fla folder> python scripts/gdn2_bench_layer.py --tree . --label <name> --out <file.json>

Part of the MFU benchmark in documents/notes/gdn2_baseline_plan.md; step 8 measured `current`
this way (19.5 ms at h12, dense 6.3). Every variant computes the layer of src/core/gdn2.py with
the same weights, and is checked against `current` on the same input (output, input gradient
and weight gradients) before it is timed. The variants, one change each:

- `k:<flag>`: a kernel option of scripts/gdn2_bench_kernel.py (gate_in, l2out, norecomp,
  vfirst); l2out normalizes q and k in the compiled graph;
- `conv:<impl>`: the three causal convolutions and their SiLU by another implementation:
  `nnconv` (the GPU's depthwise convolution), fla's `fla_triton`, `fla_gluon` (Triton >= 3.5),
  `fla_cuda` and `fla_mix` (the causal-conv1d package); fla's fuse the SiLU;
- `fused_qkv`: one [3d, d] projection and one convolution over 3d channels instead of three
  of each (the same weights, stacked);
- `fused_in`: every projection of x in one matmul (q, k, v, the two gates and the two low-rank
  inputs of the decay and the output gate);
- `normgate`: fla's FusedRMSNormGated (RMSNorm times swish of the gate, one Triton kernel each
  way) instead of what the compiler makes of RMSNorm and the gate;
- `original`: src/core/gdn2.py's own forward, untouched: `current` is this script's copy of it;
- `nodisable`: the kernel call without torch.compiler.disable, so dynamo may trace into it;
- `maxautotune`: compiled with mode="max-autotune-no-cudagraphs" (Inductor tunes its matmuls and
  fused kernels) instead of the default mode training uses;
- `best`: every change that was faster alone (by more than 0.5% and twice current's p10-p90
  spread), together; and at h12 `best-<change>`, best without that one change.

Each is compiled as training compiles a block, timed with CUDA events over --iters calls after
warm-up (median), with its peak memory. JSON rewritten after every row; --resume continues.
fla's kernels are tuned at each shape, as in scripts/gdn2_bench_kernel.py (round 2 reuses round
1's configs), and every row records the config each tuned kernel ran with and its GPU kernels.
"""

import argparse
import json
import os
import statistics
import sys
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["FLA_CACHE_RESULTS"] = (
    "0"  # as in scripts/gdn2_bench_kernel.py: tune at each shape
)

SHAPES = {  # batch, tokens, dmodel, dense q heads, kv heads (= GDN-2 heads of 128)
    "h12": (32, 2048, 768, 12, 6),
    "h16": (16, 2048, 1024, 16, 8),
}
KERNEL_FLAGS = ("gate_in", "l2out", "norecomp", "vfirst")
CONVS = ("nnconv", "fla_triton", "fla_gluon", "fla_cuda", "fla_mix")
L2_EPS = 1e-6


def unit(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().sum(-1, keepdim=True) + L2_EPS)).to(x.dtype)


def make_layer_class(
    GatedDeltaNet2, OUTPUT_GATES, chunk_gdn2, causal_conv1d, FusedRMSNormGated
):
    def recurrence(q, k, v, g, b, w, flags, A_log, dt_bias):
        kwargs = {}
        if "l2out" not in flags:
            kwargs["use_qk_l2norm_in_kernel"] = True
        if "gate_in" in flags:
            kwargs.update(use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias)
        if "norecomp" in flags:
            kwargs["disable_recompute"] = True
        if "vfirst" in flags:
            kwargs["state_v_first"] = True
        return chunk_gdn2(q, k, v, g, b, w, **kwargs)[0]

    disabled_recurrence = torch.compiler.disable(recurrence)

    def fla_conv(x, weight, backend):
        # gluon: fla's Triton entry point, dispatched to its Gluon kernels while FLA_CONV_GLUON=1,
        # which row() keeps set for the whole variant (the backward is dispatched later).
        return causal_conv1d(
            x,
            weight=weight,
            activation="silu",
            backend="triton" if backend == "gluon" else backend,
        )[0]

    disabled_fla_conv = torch.compiler.disable(fla_conv)

    @torch.compiler.disable
    def fla_norm_gate(norm, out, gate):
        return norm(out, gate)

    class Layer(GatedDeltaNet2):
        def configure(
            self,
            flags=(),
            conv="shifted",
            fused_qkv=False,
            fused_in=False,
            normgate=False,
            disable=True,
            original=False,
        ):
            self.flags, self.conv_impl, self.disable = frozenset(flags), conv, disable
            self.fused, self.fused_in, self.normgate, self.original = (
                fused_qkv,
                fused_in,
                normgate,
                original,
            )
            d, r, device = self.dmodel, self.head_dim, self.q_proj.weight.device
            with torch.no_grad():
                if fused_qkv:
                    self.qkv_proj = nn.Linear(d, 3 * d, bias=False, device=device)
                    self.qkv_proj.weight.copy_(
                        torch.cat(
                            [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight]
                        )
                    )
                    self.qkv_conv = type(self.q_conv)(3 * d, self.conv_size).to(device)
                    self.qkv_conv.weight.copy_(
                        torch.cat(
                            [self.q_conv.weight, self.k_conv.weight, self.v_conv.weight]
                        )
                    )
                if (
                    fused_in
                ):  # every projection of x in one matmul: q, k, v, b, w and the two low-rank inputs
                    parts = [
                        self.q_proj,
                        self.k_proj,
                        self.v_proj,
                        self.b_proj,
                        self.w_proj,
                        self.f_proj[0],
                        self.g_proj[0],
                    ]
                    self.in_proj = nn.Linear(
                        d, 5 * d + 2 * r, bias=False, device=device
                    )
                    self.in_proj.weight.copy_(torch.cat([m.weight for m in parts]))
                if (
                    normgate
                ):  # fla's RMSNorm * swish(gate) in one kernel, the same weight
                    if self.output_gate != "silu":
                        raise ValueError("fla's fused norm gate here is the silu gate")
                    self.fla_norm = FusedRMSNormGated(
                        r, eps=self.norm.eps, activation="swish"
                    ).to(device)
                    self.fla_norm.weight.copy_(self.norm.weight)
            return self

        def conv_silu(self, conv, y):
            if self.conv_impl == "shifted":
                return F.silu(conv(y))
            if self.conv_impl == "nnconv":
                tokens = y.shape[1]
                out = F.conv1d(
                    y.transpose(1, 2),
                    conv.weight.to(y.dtype),
                    padding=conv.kernel_size[0] - 1,
                    groups=y.shape[-1],
                )
                return F.silu(out[..., :tokens].transpose(1, 2))
            backend = self.conv_impl.removeprefix("fla_")
            return disabled_fla_conv(
                y.contiguous(), conv.weight[:, 0, :].to(y.dtype), backend
            )

        def decay(self, raw):
            """The layer's _log_decay, from W_f2 W_f1 x."""
            raw = raw.to(torch.promote_types(raw.dtype, torch.float32))
            step = F.softplus(raw + self.dt_bias)
            rate = self.A_log.to(raw.dtype).exp()[:, None]
            return -rate * step.unflatten(-1, (self.q_heads, self.head_dim))

        def forward(self, x):
            if self.original:  # src/core/gdn2.py's own forward
                return super().forward(x)
            batch, tokens, _ = x.shape
            d, r = self.dmodel, self.head_dim
            heads = (batch, tokens, self.q_heads, r)
            gate_pre = None
            if self.fused_in:
                qkv, b, w, f1, g1 = self.in_proj(x).split([3 * d, d, d, r, r], dim=-1)
                if self.fused:
                    q, k, v = self.conv_silu(self.qkv_conv, qkv).split(d, dim=-1)
                else:
                    q = self.conv_silu(self.q_conv, qkv[..., :d])
                    k = self.conv_silu(self.k_conv, qkv[..., d : 2 * d])
                    v = self.conv_silu(self.v_conv, qkv[..., 2 * d :])
                raw = self.f_proj[1](f1)
                gate_pre = self.g_proj[1](g1)
            else:
                if self.fused:
                    q, k, v = self.conv_silu(self.qkv_conv, self.qkv_proj(x)).split(
                        d, dim=-1
                    )
                else:
                    q = self.conv_silu(self.q_conv, self.q_proj(x))
                    k = self.conv_silu(self.k_conv, self.k_proj(x))
                    v = self.conv_silu(self.v_conv, self.v_proj(x))
                b, w, raw = self.b_proj(x), self.w_proj(x), self.f_proj(x)
            q, k, v = q.reshape(heads), k.reshape(heads), v.reshape(heads)
            if "l2out" in self.flags:
                q, k = unit(q), unit(k)
            g = raw.reshape(heads) if "gate_in" in self.flags else self.decay(raw)
            run = disabled_recurrence if self.disable else recurrence
            out = run(
                q,
                k,
                v,
                g,
                torch.sigmoid(b).reshape(heads),
                torch.sigmoid(w).reshape(heads),
                self.flags,
                self.A_log,
                self.dt_bias,
            )
            if gate_pre is None:  # after the kernel, as the layer itself computes it
                gate_pre = self.g_proj(x)
            if self.normgate:
                y = fla_norm_gate(self.fla_norm, out, gate_pre.reshape(heads)).flatten(
                    -2
                )
            else:
                y = self.norm(out).flatten(-2) * OUTPUT_GATES[self.output_gate](
                    gate_pre
                )
            return self.o_proj(y)

    return Layer


def rms(t):
    return t.double().square().mean().sqrt().item()


def run_once(layer, x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = layer(x)
    out.float().sum().backward()
    return out


def weight_grad(layer, name):
    """A projection's weight gradient; under `fused_in`, its rows of in_proj's (q, k, v, b, w, ...)."""
    grad = getattr(layer, name).weight.grad
    if grad is None and getattr(layer, "fused_in", False):
        d = layer.dmodel
        start = {
            "q_proj": 0,
            "k_proj": d,
            "v_proj": 2 * d,
            "b_proj": 3 * d,
            "w_proj": 4 * d,
        }[name]
        grad = layer.in_proj.weight.grad[start : start + d]
    return grad.detach().float()


NOISE = 0.005  # faster = saves more than 0.5% of current's time and twice its p10-p90 spread


def faster(row, current):
    t, c = row["fwd_bwd_ms"], current["fwd_bwd_ms"]
    return t["median"] < c["median"] - max(
        NOISE * c["median"], 2 * (c["p90"] - c["p10"])
    )


def parts(spec):
    """The separate changes in a `best` spec: its kernel flags, then its other keys."""
    return list(spec.get("flags", ())) + [k for k in spec if k != "flags"]


def without(spec, part):
    """The spec with one of its changes taken out (leave-one-out rows: what each adds to best)."""
    out = {k: (tuple(v) if isinstance(v, list) else v) for k, v in spec.items()}
    if part in out.get("flags", ()):
        out["flags"] = tuple(f for f in out["flags"] if f != part)
    else:
        out.pop(part, None)
    return out


def grads(layer, x):
    layer.zero_grad(set_to_none=True)
    x.grad = None
    out = run_once(layer, x)
    found = {"out": out.detach().float(), "dx": x.grad.detach().float()}
    for name in ("o_proj", "b_proj", "w_proj"):
        found["d" + name] = weight_grad(layer, name)
    found["dA_log"] = layer.A_log.grad.detach().float()
    found["ddt_bias"] = layer.dt_bias.grad.detach().float()
    return found


def compare(found, truth):
    return {n: rms(found[n] - truth[n]) / max(rms(truth[n]), 1e-30) for n in truth}


def timed(layer, x, iters):
    for _ in range(3):
        layer.zero_grad(set_to_none=True)
        run_once(layer, x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        layer.zero_grad(set_to_none=True)
        x.grad = None
        starts[i].record()
        run_once(layer, x)
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    n = len(times)
    return {
        "median": statistics.median(times),
        "p10": times[n // 10],
        "p90": times[(9 * n) // 10],
        "min": times[0],
        "n": n,
        "peak_extra_gib": (torch.cuda.max_memory_allocated() - base) / 2**30,
    }


def gpu_kernels(layer, x, calls=3):
    """The GPU kernels of one forward + backward, by time (ms per call): which implementation
    actually ran (fla's Gluon convolution, say, falls back to Triton without a word)."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            layer.zero_grad(set_to_none=True)
            x.grad = None
            run_once(layer, x)
        torch.cuda.synchronize()
    names, total, count = {}, 0.0, 0
    for event in prof.events():
        if str(getattr(event, "device_type", "")).endswith("CUDA"):
            us = event.time_range.elapsed_us()
            names[event.name] = names.get(event.name, 0.0) + us
            total += us
            count += 1
    top = sorted(names.items(), key=lambda kv: -kv[1])[:30]
    return {
        "kernel_ms": total / calls / 1000,
        "kernels_per_call": count / calls,
        "top": [(n[:100], round(us / calls / 1000, 3)) for n, us in top],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tree", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--variants", default="all", help="comma-separated; timed at every shape"
    )
    p.add_argument("--shapes", default="h12,h16")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--drop8", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    sys.path.insert(0, args.tree)
    import fla
    import triton
    from fla.modules.causal_conv1d import causal_conv1d
    from fla.ops.gdn2 import chunk_gdn2

    from src.core import gdn2 as gdn2_module
    from src.core.attention import build_attention
    from src.core.gdn2 import OUTPUT_GATES, GatedDeltaNet2

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gdn2_bench_kernel import (
        autotune_record,
        drop_8_warps,
        file_md5,
        retune,
        tuned_configs,
    )

    if args.drop8:
        print("dropped 8-warp variants:", drop_8_warps("ours"), flush=True)
    gdn2_module._kernel = chunk_gdn2  # the layer's own path, without its version check
    try:
        from fla.modules import FusedRMSNormGated
    except ImportError:
        FusedRMSNormGated = None
    Layer = make_layer_class(
        GatedDeltaNet2, OUTPUT_GATES, chunk_gdn2, causal_conv1d, FusedRMSNormGated
    )

    result = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            result = json.load(f)
    result.setdefault("rows", {})
    result.setdefault("failures", {})
    if result.get("pending"):  # the last run died inside this row: do not try it again
        result["failures"][
            result.pop("pending")
        ] = "the process died during this row (a crash or the time limit)"
    result["info"] = {
        "label": args.label,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "fla": fla.__version__,
        "gpu": torch.cuda.get_device_name(),
        "argv": sys.argv,
        "script_md5": file_md5(__file__),
        "kernel_script_md5": file_md5(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "gdn2_bench_kernel.py"
            )
        ),
        "tuning": "per shape",
    }

    def save():
        with open(args.out + ".tmp", "w") as f:
            json.dump(result, f, indent=1)
        os.replace(args.out + ".tmp", args.out)

    print(json.dumps(result["info"]), flush=True)
    try:
        import causal_conv1d as _cc

        have_cuda_conv = True
        result["info"][
            "causal_conv1d"
        ] = f"{getattr(_cc, '__version__', '?')} at {os.path.dirname(_cc.__file__)}"
    except Exception as error:  # noqa: BLE001
        have_cuda_conv = False
        result["info"]["causal_conv1d"] = f"not usable: {error!r}"[:500]
    have_gluon = tuple(int(v) for v in triton.__version__.split(".")[:2]) >= (3, 5)

    def specs():
        out = {"current": {}}
        for flag in KERNEL_FLAGS:
            out[f"k:{flag}"] = {"flags": (flag,)}
        for conv in CONVS:
            if conv in ("fla_cuda", "fla_mix") and not have_cuda_conv:
                continue
            if conv == "fla_gluon" and not have_gluon:
                continue
            out[f"conv:{conv}"] = {"conv": conv}
        out["fused_qkv"] = {"fused_qkv": True}
        out["fused_in"] = {"fused_in": True}
        if FusedRMSNormGated is not None:
            out["normgate"] = {"normgate": True}
        out["original"] = {"original": True}
        out["nodisable"] = {"disable": False}
        out["maxautotune"] = {"compile_mode": "max-autotune-no-cudagraphs"}
        return out

    def build(shape, spec):
        batch, tokens, d, qh, kvh = SHAPES[shape]
        torch.manual_seed(0)
        layer = Layer(d, qh, kvh).cuda()
        return layer.configure(**{k: v for k, v in spec.items() if k != "compile_mode"})

    def row(shape, name, spec, rnd, truth):
        key = f"{name}|{shape}|r{rnd}"
        if key in result["rows"] or key in result["failures"]:
            return result["rows"].get(key)
        batch, tokens, d, qh, kvh = SHAPES[shape]
        gluon = spec.get("conv") == "fla_gluon"
        if gluon:
            os.environ["FLA_CONV_GLUON"] = "1"
        result["pending"] = key
        save()
        try:
            if name == "dense":
                torch.manual_seed(0)
                layer = build_attention(
                    0,
                    attention={"type": "gqa", "qk_norm": True, "shift": True},
                    n_blocks=1,
                    dmodel=d,
                    q_heads=qh,
                    kv_heads=kvh,
                    seq_len=tokens,
                ).cuda()
            else:
                layer = build(shape, spec)
            if spec.get("compile_mode"):
                layer.compile(mode=spec["compile_mode"])
            else:
                layer.compile()
            x = torch.randn(
                batch,
                tokens,
                d,
                device="cuda",
                generator=torch.Generator("cuda").manual_seed(1),
            ).requires_grad_(True)
            t0 = time.perf_counter()
            run_once(layer, x)
            torch.cuda.synchronize()
            first = time.perf_counter() - t0
            found = {"first_call_s": first}
            if truth is not None and name != "dense":
                found["vs_current"] = compare(grads(layer, x), truth)
            found["fwd_bwd_ms"] = timed(layer, x, args.iters)
            try:
                found["profile"] = gpu_kernels(layer, x)
            except Exception as error:  # noqa: BLE001
                found["profile"] = {"error": repr(error)[:500]}
            found["tuning"] = (
                "per shape"  # rows without it: before 12-19 04:40, tuned once per process
            )
            try:
                found["autotune"] = autotune_record(result.setdefault("tunings", {}))
            except Exception as error:  # noqa: BLE001
                found["autotune"] = {"error": repr(error)[:300]}
        except Exception as error:  # noqa: BLE001
            result["failures"][key] = repr(error)[:2000]
            result.pop("pending", None)
            print(f"{key}: ERROR {error!r}"[:600], flush=True)
            traceback.print_exc(limit=4)
            save()
            return None
        finally:
            torch.compiler.reset()
            if gluon:
                os.environ.pop("FLA_CONV_GLUON", None)
        result["rows"][key] = found
        result.pop("pending", None)
        worst = max(found.get("vs_current", {"-": 0.0}).items(), key=lambda kv: kv[1])
        t = found["fwd_bwd_ms"]
        print(
            f"{key:34s} {t['median']:7.3f} ms (p10 {t['p10']:.3f}, p90 {t['p90']:.3f})  peak +{t['peak_extra_gib']:.2f} GiB"
            f"  first {first:5.1f} s  vs current: worst {worst[1]:.1e} ({worst[0]})",
            flush=True,
        )
        save()
        return found

    wanted = None if args.variants == "all" else set(args.variants.split(","))
    tuned = {}  # shape -> the configs fla tuned at it in round 1, put back for round 2
    for rnd in range(1, args.rounds + 1):
        for shape in args.shapes.split(","):
            retune(
                tuned.get(shape)
            )  # tune at this shape (round 2: round 1's configs for it)
            truth_layer = build(shape, {})
            batch, tokens, d, qh, kvh = SHAPES[shape]
            truth_layer.compile()
            xt = torch.randn(
                batch,
                tokens,
                d,
                device="cuda",
                generator=torch.Generator("cuda").manual_seed(1),
            ).requires_grad_(True)
            run_once(truth_layer, xt)
            truth = grads(truth_layer, xt)
            del truth_layer, xt
            torch.compiler.reset()
            all_specs = specs()
            # Every variant at h12, today's at h16; --variants names the ones to time at
            # every shape.
            names = list(all_specs) if shape == "h12" else ["current"]
            if wanted:
                names = [n for n in all_specs if n in wanted]
            for name in names:
                row(shape, name, all_specs[name], rnd, truth)
            current = result["rows"].get(f"current|{shape}|r1")
            if current is not None:
                better = [
                    n
                    for n in all_specs
                    if n not in ("current", "original")
                    and f"{n}|h12|r1" in result["rows"]
                    and faster(
                        result["rows"][f"{n}|h12|r1"], result["rows"]["current|h12|r1"]
                    )
                    and max(
                        v
                        for k, v in result["rows"][f"{n}|h12|r1"]
                        .get("vs_current", {"out": 1.0})
                        .items()
                        if k in ("out", "dx")
                    )
                    < 0.02
                ]
                spec = {"flags": ()}
                for n in better:
                    s = all_specs[n]
                    spec["flags"] = tuple(spec["flags"]) + tuple(s.get("flags", ()))
                    for key in (
                        "fused_qkv",
                        "fused_in",
                        "normgate",
                        "disable",
                        "compile_mode",
                    ):
                        if key in s:
                            spec[key] = s[key]
                convs = [n for n in better if n.startswith("conv:")]
                if convs:
                    fastest = min(
                        convs,
                        key=lambda n: result["rows"][f"{n}|h12|r1"]["fwd_bwd_ms"][
                            "median"
                        ],
                    )
                    spec["conv"] = all_specs[fastest]["conv"]
                result["best"] = {
                    "from": better,
                    "spec": {
                        k: (list(v) if isinstance(v, tuple) else v)
                        for k, v in spec.items()
                    },
                }
                if better and (not wanted or "best" in wanted):
                    row(shape, "best", spec, rnd, truth)
                    if shape == "h12" and len(parts(spec)) > 1:
                        for part in parts(spec):
                            row(shape, f"best-{part}", without(spec, part), rnd, truth)
            if not wanted or "dense" in wanted:
                row(shape, "dense", {}, rnd, None)
            tuned.setdefault(shape, tuned_configs())
    save()
    print("done", flush=True)


if __name__ == "__main__":
    main()
