"""Tables and MFU projections from the GDN-2 MFU benchmark's results (gdn2_bench_kernel.py,
gdn2_bench_layer.py, gdn2_bench_jax.py, gdn2_bench_cudnn.py), as markdown.

    python scripts/gdn2_bench_report.py <results dir>

The projections take one measured training step and change only the GDN-2 part: the step-8
smokes (documents/notes/gdn2_baseline_plan.md) took 5.32 s at h12 on one H100 (17.8% MFU, 192
GDN-2 layer calls per step: 12 layers x 16 micro-batches of 32) and 2.45 s at h16 on four (20.2%,
128 calls per GPU: 16 layers x 8 micro-batches of 16). MFU scales inversely with the step time,
the FLOPs being the same.

The benchmark may run on another H100 than those runs (an h12 layer took 22.1 ms on LEM's 94 GB
H100s against 19.5 on entropy's 80 GB HBM3 ones, dense v3's 6.5 against 6.3), so an option enters the
projection as its time relative to today's path on the same GPU, applied to what today's path
takes on entropy: fla's kernel 12.0 ms and the whole layer 19.5 ms per call at h12 (step 8), at
h16 scaled by the benchmark's own h16/h12 ratio.
"""

import glob
import json
import os
import sys

STEPS = {  # shape: (step seconds, MFU %, GDN-2 layer calls per step and GPU), entropy
    "h12": (5.32, 17.79, 192),
    "h16": (2.45, 20.2, 128),
}
ENTROPY_H12_MS = {
    "kernel": 12.0,
    "layer": 19.5,
}  # per call at h12, entropy's H100 (step 8)
FLA_KERNELS = (  # the GPU kernels of fla's GDN-2 path, for the per-kernel tables
    "chunk_gdn2_bwd_kernel_wy_dqkg",
    "chunk_gdn2_bwd_kernel_intra",
    "chunk_gdn2_fwd_kernel_wy",
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
    "chunk_gla_fwd_kernel_o",
    "chunk_gdn2_fwd_kernel_inter_solve",
    "chunk_gdn2_fwd_kernel_intra_token_parallel",
    "l2norm_bwd_kernel",
    "l2norm_fwd_kernel",
    "chunk_local_cumsum_vector_kernel",
)


def load(folder):
    found = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            with open(path) as f:
                found[os.path.basename(path)[:-5]] = json.load(f)
        except Exception as error:  # noqa: BLE001
            print(f"<!-- {path}: {error!r} -->")
    return found


def ms(row, key="fwd_bwd_ms"):
    return row[key]["median"] if row and key in row else None


def fmt(x, digits=2):
    return "–" if x is None else f"{x:.{digits}f}"


def project(shape, ratio, part, h16_over_h12=None):
    """(step s, MFU %) on entropy if `part` (kernel or layer) took `ratio` times today's time."""
    step, mfu, calls = STEPS[shape]
    today = ENTROPY_H12_MS[part] * (
        1.0 if shape == "h12" else (h16_over_h12 or float("nan"))
    )
    new = step + calls * today * (ratio - 1) / 1000
    return new, mfu * step / new


def tuning(row, old="check case"):
    """Where fla's kernels were tuned for this row: rows from before the per-shape change say
    nothing; the kernel bench's were tuned at its check case, the layer bench's once per process
    at h12."""
    return row.get("tuning", old)


def short(name):
    return (
        name.replace("chunk_", "")
        .replace("gated_delta_rule", "gdr")
        .replace("_kernel", "")[:22]
    )


def kernel_runs(results):
    return {
        k: v
        for k, v in results.items()
        if "rows" in v and "checks" in v and "fla" in v.get("info", {})
    }


def anchors(kernels):
    """Today's path (Triton 3.3.1, fla 0.6.1, 8-warp variants out) per shape: the follow-up's
    (k_t27_061, tuned at each shape, on the GPU of everything else in its folder), else the first
    job's per-shape-tuned end (k_t27_061_end, h12 only), else its start (tuned at the check case).
    """
    found = {}
    for shape in ("h12", "h16", "jla"):
        for run in ("k_t27_061", "k_t27_061_end", "k_t27_061_start"):
            row = kernels.get(run, {}).get("rows", {}).get(f"base|{shape}|r1")
            if row and (shape not in found):
                found[shape] = (run, row)
    return found


def kernel_tables(results):
    kernels = kernel_runs(results)
    if not kernels:
        return None, None
    anchor = anchors(kernels)
    h16_ratio = (
        ms(anchor["h16"][1]) / ms(anchor["h12"][1])
        if "h16" in anchor and "h12" in anchor
        else None
    )
    print(
        "## fla's kernel alone (forward + backward, ms, median of 30 calls, L2 flushed)\n"
    )
    print("| run | torch / Triton / fla | switches | 8 warps out | fastest set |")
    print("|---|---|---|---|---|")
    for name, r in kernels.items():
        i = r["info"]
        print(
            f"| {name} | {i['torch']} / {i['triton']} / {i['fla']} | {i.get('switches') or '–'} | {i.get('drop8')} | {r.get('best', '–')} |"
        )
    print(
        "\nToday's path, the yardstick: "
        + "; ".join(
            f"{s} {fmt(ms(row), 3)} ms ({run}, tuned at {tuning(row)})"
            for s, (run, row) in anchor.items()
        )
    )
    for shape in ("h12", "h16", "jla"):
        print(f"\n### at {shape}\n")
        print(
            "| run | option set | tuned at | r1 | r2 | fwd | GPU time | kernels | peak GiB | check fp32 / bf16 out | vs today | MFU at this size if only the kernel changes |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        lines = []
        for name, r in kernels.items():
            for key, row in r["rows"].items():
                label, s, rnd = key.split("|")
                if s != shape or rnd != "r1":
                    continue
                r2 = r["rows"].get(f"{label}|{shape}|r2")
                check = r["checks"].get(label, {})
                if check.get("passed") is None and "note" in check:
                    c = "not checked"
                elif "float32" in check:
                    c = f"{check['float32']['worst_value']:.1e} / {check['bfloat16']['errors']['out']:.1e} {'ok' if check['passed'] else 'FAIL'}"
                else:
                    c = check.get("error", "–")[:40]
                prof = row.get("profile", {})
                base = anchor.get(shape, (None, None))[1]
                ratio = ms(row) / ms(base) if base else None
                proj = "–"
                if shape in STEPS and ratio:
                    _, mfu = project(shape, ratio, "kernel", h16_ratio)
                    proj = f"{mfu:.1f}%"
                lines.append(
                    (
                        ms(row),
                        f"| {name} | {label} | {tuning(row)} | {fmt(ms(row))} | {fmt(ms(r2))} | {fmt(ms(row, 'fwd_ms'))} | {fmt(prof.get('kernel_ms'))} | {fmt(prof.get('kernels_per_call'), 0)} | {fmt(row.get('peak_extra_gib'))} | {c} | {fmt(ratio, 3)} | {proj} |",
                    )
                )
        for _, line in sorted(lines):
            print(line)
    print(
        "\n### fla's GPU kernels, ms per call: today's path and each run's fastest set at h12\n"
    )
    cols = []
    for name, r in kernels.items():
        for label in dict.fromkeys(["base", r.get("best", "base")]):
            row = r["rows"].get(f"{label}|h12|r1")
            if row and isinstance(row.get("profile", {}).get("top"), list):
                cols.append((f"{name} {label}", dict(row["profile"]["top"])))
    if cols:
        print("| kernel | " + " | ".join(c for c, _ in cols) + " |")
        print("|---|" + "---|" * len(cols))
        for k in FLA_KERNELS:
            if any(k in top for _, top in cols):
                print(
                    f"| {short(k)} | "
                    + " | ".join(fmt(top.get(k), 3) for _, top in cols)
                    + " |"
                )
    failures = {
        f"{n}: {k}": v
        for n, r in kernels.items()
        for k, v in r.get("failures", {}).items()
    }
    if failures:
        print("\nFailures:\n")
        for k, v in failures.items():
            print(f"- {k}: {v[:300]}")
    start = kernels.get("k_t27_061_start", {}).get("rows", {})
    end = kernels.get("k_t27_061_end", {}).get("rows", {}).get("base|h12|r1")
    if start.get("base|h12|r1") and end:
        print(
            f"\nToday's path at h12: {ms(start['base|h12|r1']):.3f} ms at the start (r2 {fmt(ms(start.get('base|h12|r2')), 3)};"
            f" tuned at {tuning(start['base|h12|r1'])}), {ms(end):.3f} ms at the end (tuned at {tuning(end)})."
        )
    return anchor, h16_ratio


def jax_tables(results, anchor, h16_ratio):
    r = results.get("jax")
    if not r:
        return
    i = r["info"]
    print(
        f"\n## jax-linear-attention {i.get('jla')} (JAX {i.get('jax')}), Pallas Mosaic GPU kernel\n"
    )
    checks = r.get("checks", {}).get("kernel_vs_jla_reference", {})
    if "error" in checks:
        print(f"Check failed to run: {checks['error'][:300]}\n")
    print(
        "| option | shape | r1 | r2 | back to back | fwd | check vs its token loop (out / worst) | vs fla today | MFU at this size if the kernel alone is swapped |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for key, row in sorted(r.get("rows", {}).items()):
        option, shape, rnd = key.split("|")
        if rnd != "r1":
            continue
        r2 = r["rows"].get(f"{option}|{shape}|r2")
        c = checks.get(option, {})
        cs = (
            f"{c['errors']['out']:.1e} / {c['worst_value']:.1e} ({c['worst']})"
            if "errors" in c
            else "–"
        )
        vs, proj = "–", "–"
        base = (anchor or {}).get(shape, (None, None))[1]
        if base:
            ratio = ms(row) / ms(base)
            vs = f"{ratio:.3f}"
            if shape in STEPS:
                proj = f"{project(shape, ratio, 'kernel', h16_ratio)[1]:.1f}%"
        print(
            f"| {option} | {shape} | {fmt(ms(row))} | {fmt(ms(r2))} | {fmt(row.get('fwd_bwd_back_to_back_ms'))} | {fmt(ms(row, 'fwd_ms'))} | {cs} | {vs} | {proj} |"
        )
    for k, v in r.get("failures", {}).items():
        print(f"\n- failure {k}: {v[:300]}")
    x = results.get("crosscheck", {}).get("vs_our_loop")
    if x:
        print(
            "\nThe same function as ours? Its check case against our token loop, fp64:\n"
        )
        for prefix, c in x.items():
            print(
                f"- {prefix}: output {c['errors']['out']:.1e}, worst {c['worst_value']:.1e} ({c['worst']})"
            )


def cudnn_table(results):
    r = results.get("cudnn")
    if not r:
        return
    print(
        f"\n## cuDNN frontend {r.get('cudnn_frontend')} (backend {r.get('cudnn_backend')}), gated_delta_net_v2 on {r.get('gpu')}\n"
    )
    print(f"- small call: {r.get('small_call', r.get('import_error', '?'))}")
    if "error" in r:
        print(f"- error: `{r['error'][:500]}`")
    if "h12_fwd_bwd_ms" in r:
        print(
            f"- h12 forward + backward: {r['h12_fwd_bwd_ms']['median']:.2f} ms; check {r.get('check_vs_our_loop')}"
        )


def layer_tables(results):
    """Each layer run against its own `current`, and, for the projections, against today's layer
    (layer_t27's `current`) from the same folder: one job, one GPU."""
    layers = {k: v for k, v in results.items() if k.startswith("layer_")}
    today = {
        s: layers.get("layer_t27", {}).get("rows", {}).get(f"current|{s}|r1")
        for s in ("h12", "h16")
    }
    for name, r in layers.items():
        i = r["info"]
        print(
            f"\n## The whole layer, compiled: {name} (torch {i['torch']}, Triton {i['triton']}, fla {i['fla']}; causal-conv1d: {i.get('causal_conv1d', '–')})\n"
        )
        best = r.get("best", {})
        if best:
            print(f"`best` = {best.get('from')} -> {best.get('spec')}\n")
        cur12 = r["rows"].get("current|h12|r1")
        cur16 = r["rows"].get("current|h16|r1")
        h16_ratio = (
            ms(today["h16"]) / ms(today["h12"])
            if today["h12"] and today["h16"]
            else (ms(cur16) / ms(cur12) if cur12 and cur16 else None)
        )
        for shape in ("h12", "h16"):
            current = r["rows"].get(f"current|{shape}|r1")
            yardstick = today[shape] or current
            print(
                f"Step and MFU: entropy's step with the layer at this row's time relative to {'today' + chr(39) + 's layer (layer_t27 current, same GPU)' if today[shape] else 'this run' + chr(39) + 's current'}.\n"
            )
            print(
                f"| variant | tuned | {shape} r1 | r2 | peak GiB | GPU time | kernels | worst vs current (out, dx) | vs current | vs today | step | MFU |"
            )
            print("|---|---|---|---|---|---|---|---|---|---|---|---|")
            lines = []
            for key, row in r["rows"].items():
                variant, s, rnd = key.split("|")
                if s != shape or rnd != "r1":
                    continue
                r2 = r["rows"].get(f"{variant}|{shape}|r2")
                vc = row.get("vs_current", {})
                worst = max((vc.get("out", 0.0), vc.get("dx", 0.0))) if vc else None
                ratio = ms(row) / ms(current) if current else None
                vs_today = ms(row) / ms(yardstick) if yardstick else None
                step, mfu = "–", "–"
                if vs_today and variant != "dense":
                    st, m = project(shape, vs_today, "layer", h16_ratio)
                    step, mfu = f"{st:.2f} s", f"{m:.1f}%"
                prof = row.get("profile", {})
                lines.append(
                    (
                        ms(row),
                        f"| {variant} | {tuning(row, 'h12, once')} | {fmt(ms(row))} | {fmt(ms(r2))} | {fmt(row['fwd_bwd_ms'].get('peak_extra_gib'))} | {fmt(prof.get('kernel_ms'))} | {fmt(prof.get('kernels_per_call'), 0)} | {'–' if worst is None else f'{worst:.1e}'} | {fmt(ratio, 3)} | {fmt(vs_today, 3)} | {step} | {mfu} |",
                    )
                )
            for _, line in sorted(lines):
                print(line)
            print()
        loo = {
            k.split("|")[0]: v
            for k, v in r["rows"].items()
            if k.startswith("best-") and k.endswith("|h12|r1")
        }
        best12 = r["rows"].get("best|h12|r1")
        if loo and best12:
            print(
                "What each change adds to `best` at h12 (best without it, minus best):\n"
            )
            print("| taken out | ms | adds (ms) |")
            print("|---|---|---|")
            for variant, row in sorted(loo.items(), key=lambda kv: -ms(kv[1])):
                print(
                    f"| {variant[5:]} | {fmt(ms(row))} | {fmt(ms(row) - ms(best12))} |"
                )
            print()
        if cur12 and isinstance(cur12.get("profile", {}).get("top"), list):
            base = dict(cur12["profile"]["top"])
            names = [k for k in FLA_KERNELS if k in base][:7]
            print(
                "fla's GPU kernels per row at h12, ms per call (a kernel the variant does not touch should not move):\n"
            )
            print("| row | " + " | ".join(short(k) for k in names) + " |")
            print("|---|" + "---|" * len(names))
            for key, row in r["rows"].items():
                if "|h12|" not in key or not isinstance(
                    row.get("profile", {}).get("top"), list
                ):
                    continue
                top = dict(row["profile"]["top"])
                n = row["profile"].get("kernels_per_call", 0)
                lossy = " (profile lost kernels)" if abs(n - round(n)) > 1e-6 else ""
                print(
                    f"| {key.replace('|h12|', ' ')}{lossy} | "
                    + " | ".join(fmt(top.get(k), 3) for k in names)
                    + " |"
                )
            print(
                "\nA row whose kernels per call is not a whole number lost some events of its three profiled"
                " calls in the profiler: a kernel that lost one reads a third low. Its CUDA-event timing is"
                " unaffected.\n"
            )
        for k, v in r.get("failures", {}).items():
            print(f"- failure {k}: {v[:300]}")


def main():
    results = load(sys.argv[1])
    anchor, h16_ratio = kernel_tables(results)
    jax_tables(results, anchor, h16_ratio)
    cudnn_table(results)
    layer_tables(results)


if __name__ == "__main__":
    main()
