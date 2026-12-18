"""AME score tables in host RAM, read asynchronously at decode: every number in
documents/notes/ame_async.md.

The question (Maciej, 2026-12-18): keep all of AME's score tables in CPU RAM and, the
moment token t_i is sampled, fetch its scores by token id, so that they are on the GPU
when each layer starts to sum its values. Does that work for AME recipe v5
(configs/standard/ame_h*.yaml)?

Model: time = bytes / bandwidth, one decode step, batch 1 unless stated. The bandwidths
in HW are spec-level assumptions, not measurements. Shapes are those of
configs/_model/h_balanced/base.yaml with the v5 options: d_head 64, H heads and H layers,
dmodel 64H, dff 256H (a gated FF, 3 matrices), W_V + W_O + the read gate's W_A per layer,
MHA-shaped values, vocab 50,304 of which 50,277 are real GPT-NeoX ids.

The distribution of query tokens comes from a run's token_counts.pt (trainer option
count_token_updates). The note used one AME h12 v5 run on LEM, 4.0B training tokens:
  /lustre/pd03/plgrid/plgllmefficont3/nano/plgmstefaniak/llmrandom_cemetery/
  kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/checkpoint/6609552/0/step_3814/token_counts.pt

Run: pixi run python documents/scripts/ame_async_calc.py <token_counts.pt>

Sections:
  1  sizes: the tables, the banks, one token's rows, the sink vector
  2  distinct ids per context, and how often the most frequent ids are queried
  3  per layer at batch 1: GPU floor against the row transfer
  4  step time, table path against bank path; break-even contexts
  5  the GPU row cache that hides PCIe misses
  6  gathering on the CPU, and prefill
  7  4x wider banks (bank_dhead 256)
  8  precision of the stored entries
"""

import sys

import torch

GB, GiB = 1e9, 2**30
V_PAD, V_REAL = 50304, 50277
ROW = (
    V_REAL + 1
) * 2  # one query token's row, one head-layer: every key id + the sink, 2 B
MODELS = {"h12": 12, "h16": 16, "h20": 20}
HW = {  # (GPU memory bandwidth, host link bandwidth), bytes/s
    "H100 + PCIe Gen5": (3.35e12, 50e9),  # HBM3 SXM; ~50 GB/s achieved of 64 peak
    "GH200 + C2C": (4.0e12, 450e9),  # HBM3; NVLink-C2C per direction, peak
}
NODE_RAM_GIB = {"LEM": 956, "entropy h100a": 999.6, "helios (one GH200)": 478 / 4}
CONTEXTS = (2048, 8192, 32768, 131072)
TOPK = 2048


def shapes(H):
    L, d, dff = H, 64 * H, 256 * H
    return {
        "L": L,
        "H": H,
        "head_layers": L * H,
        "w_layer": (3 * d * d + 3 * d * dff) * 2,  # bf16
        "w_step": L * (3 * d * d + 3 * d * dff) * 2 + d * V_PAD * 2,  # + the LM head
        "row_layer": H * ROW,
        "row_token": L * H * ROW,
        "v_pos": L * H * 64 * 2,  # V-cache bytes per position, all layers
        "banks": 2 * L * V_PAD * d * 2,
    }


def main(path):
    counts = torch.load(path, weights_only=False)["occurrences"].double()
    p = counts / counts.sum()
    ranked = torch.sort(counts, descending=True).values
    coverage = torch.cumsum(ranked, 0) / ranked.sum()

    def distinct(n):
        """Expected distinct ids among n independent draws from p. Real text repeats
        itself more than independent draws do, so real contexts hold fewer."""
        return float((1 - (1 - p) ** n).sum())

    def step_times(s, hw, n, B=1, topk=None, bank_row=128):
        bw_gpu, bw_link = HW[hw]
        v = B * (n if topk is None else min(n, topk)) * s["v_pos"]
        k = B * distinct(n) * s["head_layers"] * bank_row
        rows = B * s["row_token"]
        bank = (s["w_step"] + v + k) / bw_gpu
        table = max((s["w_step"] + v) / bw_gpu, rows / bw_link)
        return bank, table

    def break_even(s, hw, B, bank_row=128):
        """Smallest context at which the table path is faster than the bank path."""
        lo, hi = 1, 1_000_000
        bank, table = step_times(s, hw, lo, B, bank_row=bank_row)
        if table <= bank:
            return 0
        while hi - lo > 16:
            mid = (lo + hi) // 2
            bank, table = step_times(s, hw, mid, B, bank_row=bank_row)
            lo, hi = (mid, hi) if table > bank else (lo, mid)
        return hi

    print("== 1  sizes")
    for name, H in MODELS.items():
        s = shapes(H)
        t = s["head_layers"] * V_REAL * ROW
        print(
            f"{name}: {s['head_layers']} head-layers; tables {t / GiB:,.0f} GiB at 2 B, "
            f"{t / 2 / GiB:,.0f} GiB at 1 B (per head-layer {V_REAL * ROW / GB:.2f} GB); "
            f"banks {s['banks'] / GB:.2f} GB (tables {t / s['banks']:.0f}x); "
            f"rows: head-layer {ROW / 1e3:.1f} KB, layer {s['row_layer'] / 1e6:.2f} MB, "
            f"token {s['row_token'] / 1e6:.1f} MB; sink vector (fp32) "
            f"{V_REAL * s['head_layers'] * 4 / 1e6:.0f} MB; build "
            f"{2 * V_REAL * V_REAL * 64 * s['head_layers'] / 1e12:.0f} TFLOP"
        )
        fits = []
        for node, ram in NODE_RAM_GIB.items():
            fits.append(
                f"{node} {ram:.0f} GiB: 2 B {'fits' if t / GiB < ram else 'no'}, "
                f"1 B {'fits' if t / 2 / GiB < ram else 'no'} ({ram - t / 2 / GiB:+.0f})"
            )
        print("   " + "; ".join(fits))
        print(
            f"   split by heads over a helios node's 4 GH200s: {t / 2 / GiB / 4:.0f} GiB "
            f"each at 1 B, {t / GiB / 4:.0f} GiB at 2 B, against "
            f"{NODE_RAM_GIB['helios (one GH200)']:.0f} GiB"
        )

    print("\n== 2  distinct ids per context, and query-token coverage")
    print(
        f"tokens counted {counts.sum().item():,.0f}; ids seen {(counts > 0).sum().item():,} "
        f"of {V_REAL:,}"
    )
    print("distinct ids: " + ", ".join(f"{n:,}: {distinct(n):,.0f}" for n in CONTEXTS))
    print(
        "top ids cover: "
        + ", ".join(
            f"{c:,}: {coverage[c - 1].item() * 100:.1f}%"
            for c in (100, 1000, 2000, 3000, 10000)
        )
    )
    top = torch.argsort(counts, descending=True)[:1000]
    print(f"of the top 1,000 ids, {int((top < 5000).sum())} are below id 5,000")

    print("\n== 3  per layer, batch 1")
    for name, H in MODELS.items():
        s = shapes(H)
        for hw, (bw_gpu, bw_link) in HW.items():
            gpu = s["w_layer"] / bw_gpu
            rows = s["row_layer"] / bw_link
            hide = (s["row_layer"] * bw_gpu / bw_link - s["w_layer"]) / (
                s["v_pos"] / s["L"]
            )
            print(
                f"{name} {hw}: GPU floor {gpu * 1e6:.1f} us, rows {rows * 1e6:.1f} us "
                f"(x{rows / gpu:.2f}); step floor {s['w_step'] / bw_gpu * 1e3:.3f} ms, "
                f"rows per token {s['row_token'] / bw_link * 1e3:.2f} ms; rows hide from "
                f"n = {max(0, hide):,.0f}; link cap {bw_link / s['row_token']:,.0f} tokens/s"
            )

    print("\n== 4  step time: bank path / table path (> 1: the table is faster)")
    for name, H in MODELS.items():
        s = shapes(H)
        for hw in HW:
            ratios = []
            for n in CONTEXTS:
                bank, table = step_times(s, hw, n)
                ratios.append(f"{n // 1024}k {bank / table:.2f}")
            bank, table = step_times(s, hw, CONTEXTS[-1], topk=TOPK)
            ratios.append(f"128k top-k {bank / table:.2f}")
            print(
                f"{name} {hw}: " + ", ".join(ratios) + f"; table faster from n = "
                f"{break_even(s, hw, 1):,} (B=1), {break_even(s, hw, 64):,} (B=64)"
            )
        for hw in HW:
            bank, table = step_times(s, hw, 2048, B=64)
            print(
                f"   B=64, 2k, {hw}: bank {bank * 1e3:.2f} ms, table {table * 1e3:.2f} ms "
                f"({bank / table:.2f})"
            )

    print("\n== 5  GPU row cache that hides PCIe misses at batch 1")
    bw_gpu, bw_link = HW["H100 + PCIe Gen5"]
    for name, H in MODELS.items():
        s = shapes(H)
        need = 1 - (s["w_layer"] / bw_gpu) / (s["row_layer"] / bw_link)
        ids = (
            int(torch.searchsorted(coverage, torch.tensor(need, dtype=coverage.dtype)))
            + 1
        )
        print(
            f"{name}: hit rate {need * 100:.1f}% -> top {ids:,} ids -> "
            f"{ids * s['row_token'] / GB:.1f} GB of GPU memory"
        )

    print("\n== 6  gathering on the CPU, and prefill")
    for name, H in MODELS.items():
        s = shapes(H)
        gathered = ", ".join(
            f"{n // 1024}k {distinct(n) * s['head_layers'] * 2 / 1e6:.2f} MB"
            for n in CONTEXTS
        )
        prefill = distinct(2048) * s["head_layers"] * ROW
        print(
            f"{name}: entries the context needs, per token: {gathered}; "
            f"rows for a 2k prefill {prefill / GB:.1f} GB "
            f"({prefill / HW['H100 + PCIe Gen5'][1]:.2f} s over PCIe)"
        )

    print("\n== 7  bank_dhead 256: bank path / table path")
    for name, H in MODELS.items():
        s = shapes(H)
        for hw in HW:
            ratios = []
            for n in CONTEXTS:
                bank, table = step_times(s, hw, n, bank_row=512)
                ratios.append(f"{n // 1024}k {bank / table:.2f}")
            print(
                f"{name} {hw}: " + ", ".join(ratios) + f"; table faster from n = "
                f"{break_even(s, hw, 1, bank_row=512):,} (B=1)"
            )

    print("\n== 8  precision: worst logit error = tau*|alpha| * half a storage step")
    steps = {
        "bf16": 2.0**-9,  # half an ulp on [0.5, 1)
        "fp16": 2.0**-12,
        "int16, scale 1/32767": 0.5 / 32767,
        "int8, scale 1/127": 0.5 / 127,
    }
    for scale, origin in ((8.0 * 2.99, "h12"), (8.0 * 5.61, "h16")):
        print(
            f"tau*|alpha_2| = {scale:.1f} ({origin}): "
            + ", ".join(f"{k} {scale * v:.4f}" for k, v in steps.items())
        )
    for tau in (8.1103, 8.3497):
        rounded = torch.tensor(tau).to(torch.bfloat16).float().item()
        print(f"tau {tau} trains as bf16 {rounded} ({(rounded / tau - 1) * 100:+.2f}%)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
