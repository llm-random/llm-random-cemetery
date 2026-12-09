"""Check every number the prose of h_balanced_flops.ipynb quotes against the notebook's own functions.

The notebook's markdown quotes its defaults - GFLOPs at 1M tokens, ratios, crossovers - and nothing
ties those numbers to the code. This script runs the notebook's code cells (figures are built, not
shown), recomputes each quoted number, formats it the way the prose does, and checks that the text is
in its cell. Run it after changing a knob in the config cell or the cost model: every MISMATCH line
names the cell and the text the current model gives.

    conda activate nanollmr          # plotly and pandas, like the notebook itself
    python documents/scripts/h_balanced_flops_quotes.py [path/to/h_balanced_flops.ipynb]

The expected strings mirror the prose, so an edit that rewords a quoted sentence needs its check
here updated in the same commit. Exit status 1 on any mismatch.
"""

import contextlib
import io
import json
import re
import sys
from pathlib import Path

import plotly.graph_objects as go

NOTEBOOK = Path(__file__).with_name("h_balanced_flops.ipynb")
M = 1 << 20  # the "1M" the prose quotes


def run(path):
    """The notebook's namespace after running every code cell, with figures not rendered."""
    go.Figure.show = lambda self, *a, **k: None
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for c in json.load(open(path))["cells"]:
            if c["cell_type"] == "code":
                exec("".join(c["source"]), ns)
    return ns


def prose(path):
    """Each markdown cell's text by cell id, whitespace collapsed so line breaks do not matter."""
    return {
        c["id"]: re.sub(r"\s+", " ", "".join(c["source"]))
        for c in json.load(open(path))["cells"]
        if c["cell_type"] == "markdown"
    }


@contextlib.contextmanager
def knobs(g, **override):
    """Run with AME knobs other than the defaults: the notebook's helpers read the global KW."""
    saved = g["KW"]
    g["KW"] = saved | override
    try:
        yield
    finally:
        g["KW"] = saved


def k(x):
    return f"{round(x / 1000)}k"


def mega(x):
    return f"{x / 1e6:.2f}M"


def km(x):
    """k below a million tokens, M from there."""
    return mega(x) if x >= 1e6 else k(x)


def checks(g):
    """(cell id, the text that cell should contain at the current defaults)."""
    inf, V, KW, HV = g["inference_flops"], g["VOCAB"], g["KW"], g["H_VALUES"]
    cheaper_past, sparse_pass, ame_pass = (
        g["cheaper_past"],
        g["sparse_pass"],
        g["ame_pass"],
    )
    W, HR, HA, HM = g["WEIGHTS"], g["H_REF"], g["H_AME"], g["H_MID"]
    # FLOPs per cached position's score; AME's blocks in units of 128 H^3
    B, CA = g["BIGRAM_SCORE_FLOPS"], g["CA"]
    methods = {m[0]: m for m in g["ATTENTION_METHODS"]}
    out = []

    def need(cid, text):
        out.append((cid, text))

    def dec(H, L, variant="ame", **over):
        return inf(V, H, L, mode="decode", variant=variant, **(g["KW"] | over))

    def gf(f):
        return f.total / 1e9

    def wins(name, h=None, variant="ame", mode="decode"):
        return g["wins_past"](
            methods[name][4 if mode == "decode" else 3], mode, h, variant
        )

    def num(s):
        return int(s.replace(",", ""))

    table_gb = V * V * 2 / 1e9  # one head-layer's V x V table, 2 bytes an entry

    # cell 0: the table
    need(
        "cell-00",
        f"{table_gb:.2f} GB in bf16 and {table_gb * 100**2 / 1000:.1f} TB at `H = 100`",
    )

    tp, wp, label = g["total_params"], g["weight_params"], g["size_label"]

    def banks_x(H):
        return wp(V, H, variant="ame")["qk_banks"] / tp(
            V, H, variant="ame", banks=False
        )

    need(
        "cell-00",
        f"{banks_x(16):.1f}x the rest of the model at `H = 16` and {banks_x(100):.1f}x at "
        f"`H = 100`",
    )
    gap = max(tp(V, H, variant="ame", banks=False) / tp(V, H) - 1 for H in HV)
    assert 0 < gap < 1e-4  # "within 0.01%"
    need("cell-08", "backbone within 0.01% of it")
    need("cell-08", f"`{label(16, 'ame')}` at `H = 16`")

    # cell 12: one generated token at H = 16
    a, v, a1 = dec(16, M), dec(16, M, "vanilla"), dec(16, M, row_miss=1)
    need(
        "cell-12",
        f"AME step at {gf(a):.2f} GFLOPs at `H = 16`, against the vanilla model's "
        f"{gf(v):.1f}, at 1M tokens",
    )
    need("cell-12", f"raise the step to {gf(a1):.2f}")
    need(
        "cell-12",
        f"`{B} H²` per cached token, 1/{256 // B} of the vanilla model's `256 H²`",
    )
    need(
        "cell-12",
        f"AME: 2 · ({CA * 64:g} H³ + 64 V H) + 128 H² · (min(L, k) + miss · U(L)) + {B} H² L",
    )

    # cell 15: the ratio
    def ratios(**over):
        return [dec(H, M, "vanilla").total / dec(H, M, **over).total for H in HV]

    rt, rc = ratios(), ratios(row_miss=1)
    rtn, rcn = ratios(shift=False), ratios(row_miss=1, shift=False)
    need(
        "cell-15",
        f"**{min(rt):.1f}x** for the largest default model to **{max(rt):.1f}x** for "
        f"the smallest",
    )
    need("cell-15", f"the same spread would be {min(rc):.1f}x to {max(rc):.1f}x")
    need(
        "cell-15", f"{min(rtn):.1f}-{max(rtn):.1f}x and {min(rcn):.1f}-{max(rcn):.1f}x"
    )
    edge = [dec(H, 256, "vanilla").total / dec(H, 256).total for H in HV]
    need("cell-15", f"**{min(edge):.3f}-{max(edge):.3f}**")
    need("cell-15", f"about {k((2048 + V) / 2)} key-units")
    need(
        "cell-15",
        f"({CA / 2:g} H + V/(2H) + (min(L, k) + miss · U(L)) / 2 + {B} L / 256)",
    )
    need("cell-15", f"**256/{B} = {256 / B:.0f}x**")

    # cell 17: where a decode step is half attention
    ct = [g["crossover_exact"](H, variant="ame", mode="decode") for H in HV]
    with knobs(g, row_miss=1):
        cc = [g["crossover_exact"](H, variant="ame", mode="decode") for H in HV]
    need("cell-17", f"lands at {k(min(ct))}-{mega(max(ct))} tokens")
    need("cell-17", f"L ({CA * 128:g} H³ + 128 V H) -> L* = ({CA:g} H + V / H) / c")
    need("cell-17", f"{B} L / 128` reaches `{CA:g} H + V / H`")
    need("cell-17", f"would land at {k(min(cc))}-{k(max(cc))} with every row computed")

    # cell 20: the breakdowns
    pv = inf(V, 16, M, variant="vanilla", **KW).attention_share
    pa = inf(V, 16, M, variant="ame", **KW).attention_share
    assert f"{pv:.0%}" == f"{pa:.0%}"
    need("cell-20", f"at 1M tokens both are {pv:.0%} attention")
    need(
        "cell-20",
        f"The vanilla step is {v.attention_share:.0%} attention at a 1M-token cache",
    )
    need(
        "cell-20",
        f"costs {gf(a):.2f} GFLOPs against {gf(v):.1f}, of which "
        f"{a.selection / a.total:.0%} is the bigram selection and "
        f"{a.attn_scores / a.total:.0%} the top-k value sum",
    )
    need(
        "cell-20",
        f"make it {gf(a1):.2f} GFLOPs, {a1.score_rows / a1.total:.0%} of it the row",
    )

    # cells 22-28: the row sweeps
    need(
        "cell-22",
        f"{table_gb:.2f} GB in bf16 per head-layer and "
        f"{table_gb * 100**2 / 1000:.1f} TB over the 10,000 of `H = 100`",
    )
    s32 = [gf(dec(50, 32768, row_miss=m)) for m in g["SWEEP_ROW_MISS"]]
    need(
        "cell-22",
        f"{min(s32):.1f} to {max(s32):.1f} GFLOPs per token at 32k, against the vanilla "
        f"model's {gf(dec(50, 32768, 'vanilla')):.1f}",
    )
    assert all(
        dec(50, L, row_miss=m).total < dec(50, L, "vanilla").total
        for m in g["SWEEP_ROW_MISS"]
        for L in g["CONTEXTS"]
    )  # "the cheaper of the two at every context and every share"
    t50, c50, v50 = (
        gf(dec(50, M)),
        gf(dec(50, M, row_miss=1)),
        gf(dec(50, M, "vanilla")),
    )
    need(
        "cell-22",
        f"{t50:.1f} GFLOPs with the table and {c50:.1f} with every row computed, against "
        f"{v50:.0f} - {v50 / t50:.0f}x and {v50 / c50:.0f}x cheaper",
    )

    def weights_of(H, variant="ame"):
        return inf(V, H, 1, mode="decode", variant=variant, top_k=0, shift=False).total

    def backbone(H):
        return f"{tp(V, H, variant='ame', banks=False) / 1e9:.2f}B"

    def banks(H):
        return f"{wp(V, H, variant='ame')['qk_banks'] / 1e9:.1f}B"

    need(
        "cell-24",
        f"AME at `H = 50` has an {backbone(50)} backbone, plus {banks(50)} of banks, against "
        f"vanilla `H = 40`'s {label(40)}, so it does "
        f"{weights_of(50) / weights_of(40, 'vanilla'):.2f}x the weight work",
    )
    need(
        "cell-26",
        f"`H = 100` AME (a {backbone(100)} backbone and {banks(100)} of banks) against "
        f"`H = 80` vanilla ({label(80)}), with "
        f"{weights_of(100) / weights_of(80, 'vanilla'):.2f}x the weight work",
    )
    need(
        "cell-28",
        f"`H = 252` AME (a {backbone(252)} backbone and {banks(252)} of banks) against "
        f"`H = 200` vanilla ({label(200)}) - "
        f"{weights_of(252) / weights_of(200, 'vanilla'):.2f}x the weight work",
    )
    factors = []
    for cid, ha, hv in [
        ("cell-24", 50, 40),
        ("cell-26", 100, 80),
        ("cell-28", 252, 200),
    ]:
        pt = cheaper_past(lambda L: dec(ha, L).total < dec(hv, L, "vanilla").total)
        pc = cheaper_past(
            lambda L: dec(ha, L, row_miss=1).total < dec(hv, L, "vanilla").total
        )
        need(cid, f"**{k(pt)} tokens** with the table and {k(pc)}")
        at, ac, av = (
            gf(dec(ha, M)),
            gf(dec(ha, M, row_miss=1)),
            gf(dec(hv, M, "vanilla")),
        )
        fmt = (lambda x: f"{x:.1f}") if ha == 50 else (lambda x: f"{x:,.0f}")
        need(cid, f"{fmt(at)}-{fmt(ac)}")
        need(cid, f"{av:,.0f}")
        lo, hi = av / ac, av / at

        def short(x):
            return f"{x:.0f}" if x >= 10 else f"{x:.1f}"

        need(cid, f"{short(lo)}-{short(hi)}")
        factors.append(f"{short(lo)}-{short(hi)}x")
    need(
        "cell-24",
        f"{gf(dec(50, 4096)):.1f} against {gf(dec(40, 4096, 'vanilla')):.1f} GFLOPs per "
        f"token at a 4k cache",
    )
    need("cell-28", f"shrinks with every size class - {', '.join(factors)} -")
    need(
        "cell-28",
        f"{gf(dec(252, 4096)):,.0f}-{gf(dec(252, 4096, row_miss=1)):,.0f} against "
        f"{gf(dec(200, 4096, 'vanilla')):,.0f}",
    )

    # cell 34: the three references, and AME against an SSM
    for H in (HA, HM, HR):
        need("cell-34", g["size_label"](H, "ame"))
    need("cell-34", f"{table_gb * HR**2 / 1000:.1f} TB at `H = {HR}` in bf16")
    need(
        "cell-34",
        f"{B * HR * HR * 1000 / 1e9:.3f} GFLOPs per 1k tokens at `H = {HR}`, 1/{256 // B} "
        f"of the vanilla rate",
    )
    need(
        "cell-34",
        f"{2 * 64 * HR * 2048 * HR / 1e9:.2f} GFLOPs per token at `H = {HR}` against "
        f"Mamba-2's {10 * 64 * HR * 128 * HR / 1e9:.2f}",
    )

    # cell 36b: the prefill figure
    dense_prefill = sparse_pass(HR, M, 1.0, "prefill")
    need(
        "cell-36b",
        f"({ame_pass(HA, M, 'prefill') / dense_prefill:.2f}x at 1M), at `H = {HM}` too "
        f"({ame_pass(HM, M, 'prefill') / dense_prefill:.2f}x at 1M)",
    )

    # cell 37: where AME still wins, per generated token
    def weight_work(H):
        return (
            inf(V, H, 1, mode="decode", variant="ame", top_k=0, shift=False).total / W
        )

    A, AM, AMID = (
        ame_pass(HA, M, "decode"),
        ame_pass(HR, M, "decode"),
        ame_pass(HM, M, "decode"),
    )
    b_star = 480 * HR + V / (2 * HR)
    need("cell-37", f"AME at `H = {HA}` does {weight_work(HA):.2f}x the weight work")
    need(
        "cell-37",
        f"**{(A - W) / (256 * HR**2):,.0f} keys**, against `B* = 480 H + V/(2H) = {b_star:,.0f}`",
    )
    assert wins("MInference") == wins("dense") == wins("MoBA")
    need("cell-37", f"dense attention past {k(num(wins('dense')))} tokens")
    need(
        "cell-37",
        f"Gemma 2's 1:1 schedule past {k(num(wins('Gemma 2 1:1')))}, the 3:1 linear "
        f"hybrids past {k(num(wins('linear 3:1')))}, Gemma 3's 5:1 past "
        f"{k(num(wins('Gemma 3 5:1')))} and the 7:1 hybrids past {k(num(wins('linear 7:1')))}",
    )
    need("cell-37", f"{M / 16 / 1000:.1f}k and {0.059 * M / 1000:.1f}k at 1M")
    nsa, dsa = (sparse_pass(HR, M, methods[n][4](M), "decode") for n in ("NSA", "DSA"))
    need(
        "cell-37",
        f"just above AME's {(A - W) / (256 * HR**2) / 1000:.1f}k at 1M, where they cost "
        f"{nsa / A:.2f}x and {dsa / A:.2f}x as much as AME: AME overtakes them only past "
        f"{km(num(wins('NSA')))} and {wins('DSA')} tokens",
    )
    assert wins("local only").startswith(">")
    need(
        "cell-37",
        f"{sparse_pass(HR, M, methods['local only'][4](M), 'decode') / 1e9:.0f} GFLOPs per "
        f"token against AME's {A / 1e9:.0f} at 1M",
    )
    assert all(wins(n, mode="prefill").startswith(">") for n in methods)
    with knobs(g, row_miss=1):
        A1 = ame_pass(HA, M, "decode")
        need(
            "cell-37",
            f"AME costs {A1 / 1e9:.0f} GFLOPs per token at 1M, `B` rises to "
            f"{(A1 - W) / (256 * HR**2):,.0f} keys, and NSA and DSA stay cheaper until "
            f"{mega(num(wins('NSA')))} and {mega(num(wins('DSA')))} (at 1M AME costs "
            f"{A1 / nsa:.2f}x and {A1 / dsa:.2f}x as much)",
        )
        mid_rows = [km(num(wins(n, HM))) for n in ("NSA", "DSA")]
    with knobs(g, row_miss=0.25):
        need(
            "cell-37",
            f"crossovers are {km(num(wins('NSA')))} and {km(num(wins('DSA')))}",
        )
    # ... the AME between the two sizes
    b_mid = (AMID - W) / (256 * HR**2)
    assert b_mid < b_star
    assert wins("MInference", HM) == wins("dense", HM) == wins("MoBA", HM)
    assert wins("local only", HM).startswith(">")
    assert all(wins(n, HM, mode="prefill").startswith(">") for n in methods)
    need(
        "cell-37",
        f"AME at `H = {HM}`. It does {weight_work(HM):.2f}x the reference's weight work "
        f"rather than {weight_work(HA):.2f}x",
    )
    need("cell-37", f"**{b_mid:,.0f} keys** per query, fewer than `B*`")
    need(
        "cell-37",
        f"It beats dense attention, MInference and MoBA past {k(num(wins('dense', HM)))} "
        f"tokens, Gemma 2's 1:1 past {k(num(wins('Gemma 2 1:1', HM)))}, the 3:1 hybrids past "
        f"{k(num(wins('linear 3:1', HM)))}, Gemma 3's 5:1 past {k(num(wins('Gemma 3 5:1', HM)))} "
        f"and the 7:1 hybrids past {k(num(wins('linear 7:1', HM)))}, and NSA and DSA past "
        f"{k(num(wins('NSA', HM)))} and {k(num(wins('DSA', HM)))} ({mid_rows[0]} and "
        f"{mid_rows[1]} with every row computed)",
    )
    need(
        "cell-37",
        f"at 1M it is {nsa / AMID:.2f}x and {dsa / AMID:.2f}x cheaper per token than NSA and DSA",
    )
    # ... AME at the reference's own H, i.e. at its weights
    need("cell-37", f"{W / 1e9:.1f} GFLOPs per token")
    dense = sparse_pass(HR, M, 1.0, "decode")
    need(
        "cell-37",
        f"costs {(AM - W) / 1e9:.1f} GFLOPs on top of those weights ({AM / W:.2f}x in all) "
        f"and dense attention's {(dense - W) / 1e9:,.0f} ({dense / W:.1f}x)",
    )
    every = [n for n in methods if wins(n, HR) == "1"]
    assert sorted(every) == sorted(
        set(methods) - {"linear 3:1", "linear 7:1", "local only"}
    ), every
    assert wins("local only", HR).startswith(">")
    need(
        "cell-37",
        f"the 3:1 hybrids past {k(num(wins('linear 3:1', HR)))}, the 7:1 hybrids "
        f"past {k(num(wins('linear 7:1', HR)))}",
    )
    need(
        "cell-37",
        f"{nsa / AM:.2f}x and {dsa / AM:.2f}x cheaper per token than NSA and DSA.",
    )
    f = inf(V, HA, M, mode="decode", variant="ame", **KW)
    assert f.score_rows == 0  # the prose assumes the table
    weights = f.total - f.attn_scores - f.score_rows - f.selection
    need(
        "cell-37",
        f"Of AME's own {A / W:.2f}x over those weights at `H = {HA}`, {weights / W:.2f}x is "
        f"its bigger weights, {f.selection / W:.2f}x the bigram selection and "
        f"{f.attn_scores / W:.2f}x the value sum",
    )

    # cell 39: the caveat
    banks_gb = g["weight_params"](V, 100, variant="ame")["qk_banks"] * 2 / 1e9
    need(
        "cell-39",
        f"{table_gb * 100**2 / 1000:.1f} TB in bf16 at `H = 100`, against {banks_gb:.0f} GB "
        f"for the banks",
    )
    return out


def main(path=NOTEBOOK):
    g = run(path)
    text = prose(path)
    expected = checks(g)
    bad = [(cid, s) for cid, s in expected if s not in text[cid]]
    print(f"{len(expected) - len(bad)}/{len(expected)} quoted values match")
    for cid, s in bad:
        print(f"MISMATCH {cid}: expected {s!r}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
