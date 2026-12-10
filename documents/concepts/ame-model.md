# AME — the cost model

**Status:** the counting model behind [`../scripts/h_balanced_flops.ipynb`](../scripts/h_balanced_flops.ipynb),
2026-11-07; since 2026-11-13 a decode step reads its score row from a precomputed score table rather
than computing it (see [One generated token](#one-generated-token)); since 2026-12-09 it counts the
standard models on `ame_main` - AME recipe v5, with the attention read gate, and dense recipe v3 - and
charges the distance bias in a decode step's bigram scores. AME (Attention Memory Embedding, formerly
MAE) is the attention method in [`src/core/ame.py`](../../src/core/ame.py); what it is and why is in
[`../notes/ame_implementation.md`](../notes/ame_implementation.md) and in the design record
`~/code/research/ame/ame.md` (outside this repo). This doc covers only what parameter and FLOP
counts need. Until 2026-11-07 it was `sam-model.md`, after the method's earlier acronym; that version
predates AME's design and charged no attention cost at all, which the costs below replace.

**AMEm**, AME with its FF widened to the vanilla weight count, was the standard AME from 2026-11-27 to
12-07 (recipe v4); recipe v5 reaches the same weight count through the read gate instead. It is at the
[end of this doc](#amem--the-matched-variant), as history.

## Definition

| Quantity | Rule |
|---|---|
| everything structural | identical to the [H-balanced model](h-balanced-model.md) of the same `H` |
| the vanilla model | dense recipe v3: GQA, plus QK-norm (a temperature τ per head) and the KV shift (α, β per kv head) - `3·H` scalars per layer and no FLOPs worth counting |
| `q_proj`, `k_proj` | absent: queries and keys are rows of two banks, `E_Q` and `E_K`, gathered by token id |
| Q/K banks | `V x datt` each per layer, so `2·V·datt` per layer and `128·V·H²` in all; gathers, no FLOPs |
| `v_proj` | **full width**, `dmodel x datt`: AME is MHA-shaped, every query head has its own value head (`kv_heads` is ignored) |
| read gate `W_A` | recipe v5 (`Aelem_sig`, [`src/core/attention_gates.py`](../../src/core/attention_gates.py)): `dmodel x datt`; `sigmoid(W_A x)` scales the heads' read channel by channel before `W_O` |
| `o_proj`, FF, head, embedding, norms | unchanged |
| sinks and per-head scalars | a key and a value sink of `datt` each, α (2), β (2) and τ (1) per head: `2·datt + 5·H` per layer, no FLOPs |
| prefill score path | ordinary causal attention over the gathered rows: the vanilla `QKᵀ` + `A@V` pair work |
| decode score path | no `QKᵀ`; `A@V` over the top-k selected positions; the query token's score row, read from a precomputed `V x V` table per head and layer (computing it from the banks instead is a knob); with the KV shift, every cached position scored for the top-k, distance bias included |

Per layer the attention weights stay at `3·d²` (`d = 64H`): GQA's `q + k + v + o = d² + d²/2 + d²/2 + d²`,
and AME's `v + W_A + o = d² + d² + d²`, because its `v_proj` is full width and the read gate takes the
`d²` that dropping `q_proj` and `k_proj` leaves. With the gated FF's `12·d²` both are `15·d²` per layer,
so **AME has exactly the vanilla model's matmul weights**. With the norms (`2·d` per layer and the
head's `d`):

```
vanilla non-embedding       = H · 15·d² + 131·H² + 64·H = 61440·H³ + 131·H² + 64·H   (norms; τ, α, β)
AME backbone, non-embedding = H · 15·d² + 261·H² + 64·H = 61440·H³ + 261·H² + 64·H   (norms; sinks, τ, α, β)
AME Q/K banks               = H · 2·V·64H               = 128·V·H²
```

These are the parameters nano trains. Built from [`configs/standard/`](../../configs/standard/) on the
meta device (2026-12-09), dense and AME have 183,454,896 and 1,110,676,944 parameters at `H = 12`,
354,715,392 and 2,003,110,144 at `H = 16`, and 620,351,920 and 3,195,968,720 at `H = 20`, with the same
144.8M, 303.2M and 555.9M of matmul weights; the notebook asserts every one of these. Without the gate
(`read_gate="none"`) AME at `H = 12` has 1,103,599,056, the count
[stage_2_report.md](../notes/archive/stage_2_report.md) reports for S2-PS.

## Parameters, against the vanilla H model

Same counting convention as the H-balanced doc (GQA for the vanilla model, gated FF, untied embedding
and head), at the configs' `V = 50304`. Rows are the sizes closest to doubling the parameter count at
each step, up to a 1T-class model. "Backbone" is everything but the banks.

| H | dmodel | layers | heads | AME backbone | Q/K banks | AME total | vanilla H | backbone Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 768 | 12 | 12 | 183.5M | 927.2M | 1110.7M | 183.5M | +18,720 (+0.010%) |
| 16 | 1024 | 16 | 16 | 354.7M | 1648.4M | 2003.1M | 354.7M | +33,280 (+0.009%) |
| 20 | 1280 | 20 | 20 | 620.4M | 2575.6M | 3196.0M | 620.4M | +52,000 (+0.008%) |
| 24 | 1536 | 24 | 24 | 1004.0M | 3708.8M | 4712.8M | 1004.0M | +74,880 (+0.007%) |
| 32 | 2048 | 32 | 32 | 2219.6M | 6593.4M | 8813.0M | 2219.4M | +133,120 (+0.006%) |
| 40 | 2560 | 40 | 40 | 4190.1M | 10.30B | 14.49B | 4189.9M | +208,000 (+0.005%) |
| 50 | 3200 | 50 | 50 | 8002.6M | 16.10B | 24.10B | 8002.3M | +325,000 (+0.004%) |
| 64 | 4096 | 64 | 64 | 16.52B | 26.37B | 42.89B | 16.52B | +532,480 (+0.003%) |
| 80 | 5120 | 80 | 80 | 31.97B | 41.21B | 73.18B | 31.97B | +832,000 (+0.003%) |
| 100 | 6400 | 100 | 100 | 62.09B | 64.39B | 126.48B | 62.09B | +1,300,000 (+0.002%) |
| 126 | 8064 | 126 | 126 | 123.72B | 102.22B | 225.94B | 123.72B | +2,063,880 (+0.002%) |
| 158 | 10112 | 158 | 158 | 243.36B | 160.74B | 404.10B | 243.36B | +3,245,320 (+0.001%) |
| 200 | 12800 | 200 | 200 | 492.82B | 257.56B | 750.37B | 492.81B | +5,200,000 (+0.001%) |
| 252 | 16128 | 252 | 252 | 984.86B | 408.90B | 1393.76B | 984.86B | +8,255,520 (+0.001%) |

AME's backbone is the vanilla model's plus its sinks and two more scalars per head than the vanilla
model's three: `(2·datt + 2·H)·H = 130·H²` more, under 0.01% at every size. The banks scale as `H²`
against the backbone's `H³`, so they are 5.1x the backbone at `H = 12`, 1.0x at `H = 100` and 0.42x at
`H = 252`. Any comparison has to say which count it matches; `ame_experiments.md` matches tokens and
reports both.

## Inference FLOPs, against the vanilla H model

2 FLOPs per active parameter per token, the score path counted exactly. The banks and extras cost
nothing; what the score path costs depends on the pass.

### A prefill: dense attention

An AME prefill is ordinary causal attention, so it pays the vanilla score path, and since recipe v5 it
pays the vanilla weights too: the two prefills cost the same.

```
AME and vanilla prefill = 2·L·(61440·H³ + 64·V·H) + 128·H²·L²
```

| H | 4k ctx | 32k ctx | 1M ctx |
|---:|---:|---:|---:|
| 12 | 1.50 | 29.3 | 20,570 |
| 16 | 3.03 | 55.1 | 36,665 |
| 20 | 5.41 | 91.4 | 57,461 |
| 24 | 8.83 | 139.9 | 83,008 |
| 32 | 19.5 | 279.4 | 148,554 |
| 40 | 36.7 | 486.0 | 233,697 |
| 50 | 69.6 | 857.5 | 368,288 |
| 64 | 142.4 | 1,632 | 610,670 |
| 80 | 273.6 | 2,958 | 967,232 |
| 100 | 527.4 | 5,422 | 1,536,900 |
| 126 | 1,044 | 10,263 | 2,492,948 |
| 158 | 2,043 | 19,346 | 4,022,662 |
| 200 | 4,118 | 37,752 | 6,661,647 |
| 252 | 8,198 | 73,218 | 11,001,075 |

TFLOPs per prefill, either family. Before recipe v5 an AME prefill saved the deleted `W_Q`/`W_K`
matmuls, 3.9-6.6% at 4k and 0.1-1.2% at 1M; the read gate spends them.

### One generated token

A decode step has no `QKᵀ`: the score of key `j` is an entry of the query token's score row
`R = T[t_i, ·]`, its row of `T = Ê_Q·Ê_Kᵀ`, the table of every query type against every key type -
one `V x V` table per head and layer. The counts here take `T` as **precomputed**, so reading a row
costs no FLOPs (since 2026-11-13; until then every row was computed from the banks). What a step
pays (design §4.4; `ame_implementation.md`, "At decode"):

```
vanilla:  2·(61440·H³ + 64·V·H) + 256·H²·L
AME:      2·(61440·H³ + 64·V·H) + 128·H²·(min(L, k) + miss·U(L)) + 4·H²·L
```

- `min(L, k)`: the value sum over the top-k positions, `k = 2048`;
- `miss·U(L)`: computing the row from the banks instead - a `d_head` dot product per head for each of
  the `U(L)` distinct types in the context (`U(L) = 2.55·L^0.76`, capped at `L` and `V`: a fit to the
  design's Zipf estimates, reaching the vocab at ~450k tokens) - on the share `miss` of steps that do.
  **0 by default**, since the table is precomputed. Computing is the design record's own plan (§2.1):
  the full table is `V²` entries per head and layer, 5.06 GB in bf16 and `5.06·H²` GB in all (729 GB
  at `H = 12`, 50.6 TB at `H = 100`), so it stores only the banks and caches the rows of frequent
  query tokens;
- `4·H²·L`: with the KV shift a key's score is `τ(α₁R[t_j] + α₂R[t_{j−1}]) − m(i−j)`, so the top-k index
  is keyed by bigram and every cached position is scored: two row reads weighted and summed (3 FLOPs,
  τ folded into the α's) and the distance bias (1), 4 FLOPs per head. Until 2026-12-09 this doc
  charged 3 and left the bias out.

| H | 4k cache (AME / vanilla) | 32k cache | 1M cache |
|---:|---|---|---|
| 12 | 0.33 / 0.44 (−25.2%) | 0.35 / 1.50 (−76.9%) | 0.93 / 38.9 (−97.6%) |
| 16 | 0.68 / 0.87 (−22.5%) | 0.71 / 2.75 (−74.3%) | 1.75 / 69.3 (−97.5%) |
| 20 | 1.22 / 1.53 (−20.1%) | 1.27 / 4.47 (−71.6%) | 2.89 / 108.5 (−97.3%) |
| 24 | 2.01 / 2.46 (−18.1%) | 2.08 / 6.69 (−68.9%) | 4.42 / 156.5 (−97.2%) |
| 32 | 4.52 / 5.31 (−14.9%) | 4.64 / 12.8 (−63.9%) | 8.80 / 279.1 (−96.8%) |
| 40 | 8.57 / 9.80 (−12.6%) | 8.75 / 21.5 (−59.4%) | 15.3 / 437.6 (−96.5%) |
| 50 | 16.4 / 18.3 (−10.5%) | 16.7 / 36.7 (−54.5%) | 26.8 / 686.8 (−96.1%) |
| 64 | 33.8 / 36.9 (−8.5%) | 34.2 / 67.0 (−48.9%) | 50.9 / 1,132 (−95.5%) |
| 80 | 65.2 / 70.1 (−7.0%) | 65.9 / 117.1 (−43.7%) | 92.0 / 1,781 (−94.8%) |
| 100 | 126.3 / 134.0 (−5.7%) | 127.5 / 207.4 (−38.5%) | 168.1 / 2,808 (−94.0%) |
| 126 | 251.0 / 263.3 (−4.6%) | 252.9 / 379.8 (−33.4%) | 317.4 / 4,508 (−93.0%) |
| 158 | 492.6 / 511.9 (−3.8%) | 495.5 / 695.1 (−28.7%) | 596.9 / 7,187 (−91.7%) |
| 200 | 995.5 / 1,026 (−3.0%) | 1,000 / 1,320 (−24.2%) | 1,163 / 11,722 (−90.1%) |
| 252 | 1,986 / 2,035 (−2.4%) | 1,993 / 2,501 (−20.3%) | 2,251 / 19,015 (−88.2%) |

GFLOPs per generated token at the defaults. Three readings:

1. **At a short cache the whole win is the score path** - 2.4-25.2% at 4k, all of it AME's top-k value
   sum and bigram scores against the vanilla `QKᵀ` and `A@V`, since the weights are the same.
2. **At a long cache the vanilla model pays for every key and AME for `k` of them**: 88.2-97.6%
   cheaper at 1M, less for large models, whose weights (`H³`) are a bigger counterweight to the score
   path (`H²`).
3. **AME's own score cost is not small, even with the table**: at `H = 16` and 1M it is 65% of the
   step, 61 points of it the bigram selection; computing every row as well would take the step from
   1.75 to 3.40 GFLOPs, 49% of it the row. Against a vanilla model that runs a sparse method rather
   than dense attention the comparison is much closer - see
   [../notes/long-context-attention.md](../notes/long-context-attention.md) and the notebook's last two
   figures.

## The AME knobs

| knob | default | what it charges |
|---|---|---|
| `prefill_cost` | 1.0 | share of the dense score path a prefill pays; 1 is AME as designed |
| `top_k` | 2048 | positions whose values a decode step sums, per head (`None` = all) |
| `row_miss` | 0.0 | share of decode steps that compute the score row from the banks instead of reading the precomputed table |
| `shift` | True | the KV shift's bigram selection, `4·H²·L` per decode step |
| `read_gate` | `"elementwise"` | the architecture, not a cost: recipe v5's read gate (`dmodel x datt`), `"headwise"` (`dmodel x heads`) or `"none"` (the AME before v5, `d²` per layer fewer) |
| `heaps` | (2.55, 0.76) | the distinct-type estimate `U(L) = a·L^b`, used when rows are computed |

At `H = 16`, GFLOPs per generated token:

| cache | no attention cost | table, no shift | table (default) | 25% of rows computed | every row computed | vanilla |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0.606 | 0.673 | 0.678 | 0.689 | 0.724 | 0.875 |
| 32,768 | 0.606 | 0.673 | 0.707 | 0.763 | 0.933 | 2.754 |
| 262,144 | 0.606 | 0.673 | 0.942 | 1.216 | 2.039 | 17.786 |
| 1,048,576 | 0.606 | 0.673 | 1.747 | 2.159 | 3.396 | 69.326 |

"No attention cost" is every cost knob off - what this cost model assumed before AME was designed - and
it is flat at the weights. The table is worth most at long contexts: 1.75 GFLOPs at 1M, against 3.40
if every row is computed. With it the shift's selection is the only cost still growing, 1.07 GFLOPs
of the 1.75, and the default is 40x under the vanilla model at 1M (20x if every row is computed).

## AMEm — the matched variant

`m` is for *matched*: AME with `dff` raised until everything except the banks has the vanilla
parameter count of the same `H`. Without the read gate, dropping `q_proj` and `k_proj` frees `1.5·d²`
per layer and the full-width `v_proj` takes `0.5·d²` of it back, which leaves `d²`; each unit of `dff`
costs `3·d` (gate + up + down), so:

```
3·d·Δdff = d²   ->   Δdff = d/3 = 64H/3
dff(AMEm) = 256·H + 64·H/3 ≈ 277.3·H ≈ 4.33·dmodel,   rounded to a multiple of 32
```

`64H/3` is a multiple of 32 only when 3 divides `H`, so the match is exact at `H = 12, 24, 126, 252`
and within 0.15% elsewhere: `dff` is 3328, 4448 and 5536 at `H = 12`, 16 and 20.

**The standard AME configs were AMEm from 2026-11-27 to 12-07** (recipe v4,
[`configs/standard/`](../../configs/standard/)): `common.dff: ${eval:'32 * round(26 * ${common.h} / 3)'}`
was the rule above, and the dense configs kept `256·H`. Built from the configs, with each bank
counted at the one row a token reads and dense's QK-norm and shift scalars included, AME's active
parameters matched dense's to +0.020% at h12, +0.166% at h16 and −0.115% at h20, and its training
FLOPs per token to +0.010%, +0.150% and −0.116%. Since 2026-12-07 (recipe v5) that `d²` pays for the
read gate `Aelem_sig` instead: its `W_A` is dmodel² weights per layer, so the FF is back at `256·H`,
and AME matches dense to +0.020%, +0.019% and +0.017%
([ame_attention_gate.md](../notes/ame_attention_gate.md#matching)).

Under this cost model AMEm and recipe v5 differ only in where the `d²` goes, so they cost the same per
token to within the `dff` rounding - AMEm's weight work is 0.17% above v5's at `H = 16`, 0.15% below at
`H = 20` and equal at `H = 12` - and the tables above stand for both. The notebook dropped AMEm on
2026-12-09; the AMEm tables this doc used to carry are in its git history.

## Where the numbers come from

[`../scripts/h_balanced_flops.ipynb`](../scripts/h_balanced_flops.ipynb) - `inference_flops(...,
variant="ame")`, with the four AME cost knobs and `read_gate`; the tables above are generated from its
functions. The FLOP model (2 FLOPs per active parameter per token, exact causal pair counting, what is
excluded) is in its first cell. The vanilla counts here use the configs' vocab of 50,304;
[`h_balanced_params.py`](../scripts/h_balanced_params.py) and the H-balanced doc's table still use
50,257, so they differ in the last digit at small `H`.
