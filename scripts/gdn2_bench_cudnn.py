"""Tries cuDNN's GDN-2 (`cudnn.linear_attention.gated_delta_net_v2`, cuDNN frontend 1.35.1) on
this GPU, for the MFU benchmark in documents/notes/gdn2_baseline_plan.md.

    python scripts/gdn2_bench_cudnn.py --out <file.json>

The frontend's only GDN-2 engine, FROST, is written for SM100 / SM103 / SM107 (its docstring
in cudnn/linear_attention/frost/gdn2_engine.py), so on an H100 the call should be refused.
This records how. Should it run, it is checked against the token loop of src/core/gdn2.py and
timed at h12's shape, forward + backward, as scripts/gdn2_bench_kernel.py times fla.
The op takes packed tokens: q, k [T, H, K], v [T, H, V], g and the erase gate [T, H, K], the
write gate [T, H, V], and cu_seqlens over the sequences.
"""

import argparse
import json
import statistics
import sys
import traceback

import torch
import torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tree", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=30)
    args = p.parse_args()
    sys.path.insert(0, args.tree)
    from src.core.gdn2 import gdn2_reference

    found = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
    }

    def save():
        with open(args.out, "w") as f:
            json.dump(found, f, indent=1)

    try:
        import cudnn

        found["cudnn_frontend"] = getattr(cudnn, "__version__", "?")
        found["cudnn_backend"] = (
            cudnn.backend_version() if hasattr(cudnn, "backend_version") else "?"
        )
        from cudnn.linear_attention import gated_delta_net_v2
    except Exception as error:  # noqa: BLE001
        found["import_error"] = repr(error)[:2000]
        traceback.print_exc()
        save()
        print(json.dumps(found, indent=1))
        return

    def make(batch, tokens, heads, dim, seed):
        gen = torch.Generator("cuda").manual_seed(seed)

        def r(*s):
            return torch.randn(*s, device="cuda", generator=gen)

        n = batch * tokens
        x = {
            "q": F.silu(r(n, heads, dim)).bfloat16(),
            "k": F.silu(r(n, heads, dim)).bfloat16(),
            "v": F.silu(r(n, heads, dim)).bfloat16(),
            "g": -F.softplus(r(n, heads, dim)) * 0.1,
            "b": torch.sigmoid(r(n, heads, dim)).bfloat16(),
            "w": torch.sigmoid(r(n, heads, dim)).bfloat16(),
        }
        x = {k: t.requires_grad_(True) for k, t in x.items()}
        cu = torch.arange(0, n + 1, tokens, device="cuda", dtype=torch.int32)
        return x, cu

    def call(x, cu):
        return gated_delta_net_v2(
            x["q"],
            x["k"],
            x["v"],
            x["g"],
            x["b"],
            x["w"],
            cu,
            use_qk_l2norm_in_kernel=True,
        )[0]

    # The refusal (or not), at a small shape.
    x, cu = make(2, 512, 2, 128, seed=1)
    try:
        o = call(x, cu)
        do = torch.randn_like(o)
        o.backward(do)
        found["small_call"] = "ran"
    except Exception as error:  # noqa: BLE001
        found["small_call"] = "refused"
        found["error"] = f"{type(error).__name__}: {error}"[:3000]
        print(found["error"], flush=True)
        save()
        print(json.dumps(found, indent=1))
        return

    # It ran: the same function as ours? Our loop takes [B, T, heads, dim], in fp64.
    def unpack(t):
        return t.detach().double().view(2, 512, *t.shape[1:]).requires_grad_(True)

    leaves = {k: unpack(t) for k, t in x.items()}
    ref = gdn2_reference(*(leaves[k] for k in ("q", "k", "v", "g", "b", "w")))
    ref.backward(do.double().view(2, 512, *do.shape[1:]))

    def rms(t):
        return t.double().square().mean().sqrt().item()

    errors = {"out": rms(o.double().view_as(ref) - ref) / rms(ref)}
    for k in leaves:
        errors["d" + k] = rms(
            x[k].grad.double().view_as(leaves[k]) - leaves[k].grad
        ) / max(rms(leaves[k].grad), 1e-30)
    found["check_vs_our_loop"] = errors
    print("check:", errors, flush=True)

    # And its time at h12's shape.
    x, cu = make(32, 2048, 6, 128, seed=0)
    do = torch.randn(32 * 2048, 6, 128, device="cuda", dtype=torch.bfloat16)
    flush = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    for _ in range(3):
        call(x, cu).backward(do)
    times = []
    for _ in range(args.iters):
        for t in x.values():
            t.grad = None
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        call(x, cu).backward(do)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    found["h12_fwd_bwd_ms"] = {
        "median": statistics.median(times),
        "min": min(times),
        "n": len(times),
    }
    save()
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
