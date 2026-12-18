# AME: score tables in host RAM, read asynchronously at decode

**Status (2026-12-18): proposed. This is an analysis; nothing is built.** No AME decoder
exists yet (P3 in [ame_inference_plan.md](ame_inference_plan.md)). The question (Maciej,
2026-12-18): put every AME score table in CPU RAM. The moment token t_i is sampled, fetch
its scores by token id, so that they are on the GPU when each layer sums its values. The
model is AME recipe v5 (`configs/standard/ame_h{12,16,20}.yaml`). Every number below comes
from [`documents/scripts/ame_async_calc.py`](../scripts/ame_async_calc.py).

## Verdict

| Hardware | Tables fit in RAM | Rows ready in time, batch 1 | Decode speed against scores from the banks, h16 |
|---|---|---|---|
| LEM, entropy: H100 + PCIe Gen5 | h12 at 2 B; h16 at 1 B; h20 no | only from 33–41k tokens of context | 0.41× at 2k, 0.57× at 8k, 1.14× at 32k, 1.13× at 128k |
| helios: GH200 + NVLink-C2C | only h12 at 1 B, split over a node's 4 GPUs | yes, at any context (layer 0 aside) | 1.06× at 2k, 1.13× at 8k, 1.18× at 32k; 1.94× at 128k with top-k |
| either, batch 64, 2k of context | | no: the link is the limit | 0.07× (PCIe), 0.50× (GH200) |

- **The idea is sound for v5.** Every score depends only on token ids and distance. So all
  L layers' scores can be requested the moment t_i is sampled, and they are never stale.
  What decides the outcome is the link from RAM to the GPU.
- **On the PCIe hosts it makes decode slower** below 24–29k tokens of context. That is
  beyond what the current models reach: their flattest head reaches 8.1–8.7k tokens.
- **Where it works (GH200, batch 1), the gain is small.** It removes only the score side of
  decode traffic, at most 19%. It is worth about 2× only together with top-k value reads at
  long context. And a GH200's CPU memory holds only h12.
- **Wider banks make it better.** With `bank_dhead` 256 it is 1.22–1.70× on GH200 at h16:
  the tables do not grow with the bank width, and the bank path does.

## 1. What v5 lets the host supply

The score of head h in layer ℓ, from query position i (token t_i) to key position j ≤ i:

```
s_ij = τ_h·α_h1·T_h[t_i, t_j] + τ_h·α_h2·T_h[t_i, t_{j−1}] − m_h·(i − j)
T_h[a, b] = norm(E_Q[a]) · norm(E_K[b])  ∈ [−1, 1]          one table per head and layer
```

- **One row per head-layer per step is enough.** The QK-norm normalizes the bank rows
  before the KV-shift mix (`AMEAttention._mixed_qkv`). So both terms are entries of the
  same row `T_h[t_i, ·]`. At j = 0 the α₂ term is zero, because `_shift1` pads with zeros.
- **The sink logit depends only on t_i.** It is τ_h·norm(E_Q[t_i])·k_sink,h, where k_sink is
  a learned, unnormalized vector, and the sink has no distance bias (`_attend_flex`).
  - That makes it one fp32 vector per head-layer, 29 / 51 / 80 MB for the whole model at
    h12 / h16 / h20. It belongs on the GPU, not in RAM.
  - It matters: the sink takes 7–33% of the attention (h12, per layer, W&B `f61hxi18`).
- **Computed on the GPU, as now:**
  - the distance bias (the slopes are a fixed buffer);
  - the values: V = W_V·x depends on the context, so the V-cache stays in GPU memory. The
    β-shift needs one raw `v_{i−1}` per layer besides the cache;
  - the read gate and W_O, which act on the kernel's output.
- **Prefill cannot use the tables.** A 2k prompt needs 16.5 / 29.3 / 45.8 GB of rows,
  0.33 / 0.59 / 0.92 s over PCIe. It runs from the banks with the training kernels, so the
  banks are on the GPU in any case.
- **What would break the premise:** a bank gate that reads x (`context`, `stem`), or
  learnable slopes. v5 has neither.

## 2. Sizes, and where they fit

A table has 50,277 rows, one per real token id (the vocab is padded to 50,304). It has
50,277 + 1 columns: the key ids and the sink. At 2 bytes per entry that is 5.06 GB per
head-layer.

| | h12 | h16 | h20 |
|---|---|---|---|
| head-layers | 144 | 256 | 400 |
| all tables, 2 B per entry | 678 GiB | 1,205 GiB | 1,883 GiB |
| all tables, 1 B per entry | 339 GiB | 603 GiB | 942 GiB |
| banks they come from (bf16) | 1.85 GB | 3.30 GB | 5.15 GB |
| one token's rows, all head-layers | 14.5 MB | 25.7 MB | 40.2 MB |

RAM per node, from Slurm:
- **LEM** (956 GiB, 4 H100) and **entropy h100a** (999.6 GiB, 8 H100), both checked
  2026-12-18. h12 fits at 2 B, in about 70% of the node. h16 fits only at 1 B. h20 does not
  fit: at 1 B it leaves 14 GiB (LEM) and 58 GiB (entropy).
- **helios** (478 GiB per node of 4 GH200, about 120 GiB per GH200). This was recorded in
  November and not re-checked: helios' SSH was closed on 2026-12-18.
  - A GPU reaches only its own GH200's memory at C2C speed.
  - So only h12 at 1 B fits, split by heads over the node's four GPUs: 85 GiB each.

The tables hold nothing the banks don't. T has rank 64 and is stored 393× larger than the
banks. Computing the tables is 47 / 83 / 129 TFLOP, a fraction of a second on an H100.
Moving them to RAM takes 13–20 s at PCIe speed.

## 3. Ready when attention starts? Batch 1

t_i exists only when step i−1 ends, so there is no time before layer 0. The fetch is a
pipeline over layers: layer ℓ's rows (H × 100.6 KB) must arrive before layer ℓ's attention.

The GPU time below is a floor: the layer's weights divided by the memory bandwidth. A real
decoder takes longer per layer because of kernel launches. That makes hiding easier; P3
would measure it.

| per layer | h12 | h16 | h20 |
|---|---|---|---|
| GPU floor, H100 (3.35 TB/s) | 5.3 µs | 9.4 µs | 14.7 µs |
| rows over PCIe Gen5 (50 GB/s) | 24.1 µs | 32.2 µs | 40.2 µs |
| GPU floor, GH200 (4.0 TB/s) | 4.4 µs | 7.9 µs | 12.3 µs |
| rows over NVLink-C2C (450 GB/s) | 2.7 µs | 3.6 µs | 4.5 µs |

- **Over PCIe the step is link-bound.** A layer's rows take 2.7–4.6× its GPU floor. One
  token costs 0.29 / 0.51 / 0.80 ms, against step floors of 0.086 / 0.181 / 0.332 ms. The
  rows hide only once the V-cache reads lengthen the GPU side, from 41k / 37k / 33k tokens
  of context.
- **Over C2C the rows hide** at any context: they take 0.36–0.61× of the floor.
- **Layer 0 has nothing to hide behind.** Only the embedding, the norm and W_V run before
  its attention, so it waits for its whole transfer: 24–40 µs over PCIe, 3–5 µs over C2C.
  The fix is to score layer 0, and any row that arrives late, from the banks. The scores are
  the same, so the pipeline never stalls.

## 4. Against scores from the banks on the GPU

The alternative needs no RAM. P3's "AME exact" decoder computes the entries it needs from
the banks: one 128 B bank row per distinct id in the context, and 64 multiply-adds each.
Step time on that path = (weights + V-cache + bank rows) ÷ GPU bandwidth. With the tables
it is the larger of (weights + V-cache) ÷ GPU bandwidth and rows ÷ link bandwidth.

Distinct ids per context are estimated as independent draws from the measured unigram
distribution (section 5): 1,138 at 2k, 3,439 at 8k, 8,974 at 32k, 19,339 at 128k. Real text
repeats itself more, so real contexts hold fewer ids, which favours the bank path.

Bank path ÷ table path at batch 1 (above 1: the tables are faster):

| | 2k | 8k | 32k | 128k | 128k, top-k 2048 | tables faster from |
|---|---|---|---|---|---|---|
| h12, PCIe | 0.36 | 0.52 | 1.09 | 1.13 | 0.70 | 28.7k |
| h16, PCIe | 0.41 | 0.57 | 1.14 | 1.13 | 0.76 | 26.3k |
| h20, PCIe | 0.47 | 0.63 | 1.16 | 1.13 | 0.82 | 23.7k |
| h12, GH200 | 1.06 | 1.14 | 1.19 | 1.13 | 2.09 | any |
| h16, GH200 | 1.06 | 1.13 | 1.18 | 1.13 | 1.94 | any |
| h20, GH200 | 1.05 | 1.11 | 1.16 | 1.13 | 1.81 | any |

- **Without top-k the gain is capped at 19%,** the score side's share of the traffic. At
  long context the V-cache dominates: 32.8 KB per position at h16, as much as dense's K+V
  cache, and the tables do not touch it. The grouped layouts of branch `ame_kv` (`gqa`,
  `gqka`) halve the V-cache but not the tables, so the score side's share grows there.
- **With top-k the tables pay off on GH200.** Reading only k = 2048 values per head makes
  the bank reads the larger cost, and the tables are worth 1.8–2.1× at 128k there.
  - Over PCIe the link then sets the floor (0.51 ms per token at h16), so top-k does not
    help.
  - The model was not trained with top-k (`research/ame/ame.md` §5.1).

## 5. Batches, a GPU row cache, gathering on the CPU

- **Batches.** Rows are fetched per sequence, so the link caps throughput per GPU at any
  batch size:
  - 3,453 / 1,942 / 1,243 tokens/s over PCIe, 31,077 / 17,481 / 11,188 over C2C (h12 /
    h16 / h20);
  - at batch 64 and 2k of context, an h16 step takes 1.82 ms from the banks against
    3.66 ms with tables on GH200, and 2.18 ms against 32.95 ms over PCIe;
  - at batch 64 the tables win only from about 4.5k (GH200) and 42k (PCIe) tokens of context.
- **Query tokens, measured.** From the h12 run's token counts (4.0B training tokens):
  - the top 1,000 ids cover 63.6% of tokens, 2,000 cover 71.6%, 3,000 cover 76.4% and
    10,000 cover 89.6%;
  - 998 of the 50,277 ids never occur.
- **A GPU row cache** can hide the PCIe misses at batch 1. It must hit 78.1 / 70.8 / 63.5%
  of steps:
  - that means the rows of the top 3,494 / 1,874 / 991 ids, 50.6 / 48.2 / 39.9 GB of GPU
    memory;
  - a row cache filled from the banks gets the same hits without the host tables
    (`research/ame/ame.md` §2.1).
- **Gathering on the CPU** shrinks the link traffic. If the CPU sends only the entries the
  context needs, the link carries 0.58 MB per token at h16 and 2k (9.9 MB at 128k) instead
  of 25.7 MB. But then, every step, the CPU must:
  - learn t_i from the GPU;
  - read up to 25.7 MB of rows from its memory. At short context it reads less: 958 of the
    1,000 most frequent ids are below id 5,000, so their entries sit in the first 10 KB of
    each row;
  - for each distinct id in the context, do one random read per head-layer (256 at h16).

  The limit moves to the host's cores and memory, and it grows with the batch.

## 6. How precisely to store the entries

An error δ in an entry becomes a logit error of τ_h·|α|·δ. From W&B, at the last logged step
of `f61hxi18` (h12) and `apwaw6a9` (h16):
- τ stayed near its init of 8: layer means 7.75–8.35, lowest head 6.76.
- α₂ reaches 2.99 at h12 (layer 8) and 5.61 at h16 (layer 6), counting layers from 0. So
  τ·|α₂| reaches about 24 and 45.
- α₁ is not logged; its term adds to these errors.

| storage | bytes | worst logit error, τ·\|α\| = 24 | τ·\|α\| = 45 |
|---|---|---|---|
| bf16 | 2 | 0.047 | 0.088 |
| fp16 | 2 | 0.006 | 0.011 |
| int16, scale 1/32767 | 2 | 0.0004 | 0.0007 |
| int8, scale 1/127 | 1 | 0.094 | 0.177 |

- **Use fp16 or int16, not bf16.** The entries lie in [−1, 1], so fp16 is 8× finer at the
  same size. bf16's worst case is of the order of training's own bf16 q·k. But it is a fixed
  error per (query, key) pair, repeated every time the pair occurs.
- **int8 needs a measurement before it is used.** h16 needs it to fit in LEM's RAM.
- **Use the bf16-rounded constants to reproduce training.** Training multiplies by
  `tau.to(bf16)` and `alpha.to(bf16)` (`_mixed_qkv`). τ = 8.11 trained as 8.125 (+0.18%),
  and 8.35 as 8.375 (+0.30%).
- **The test needs no stored table.** Compute T from an export's banks, round it to each
  format, and replay final_ce.

## 7. Wider banks

With `bank_dhead` 256 (branch `ame_bank_width`, −0.019 at h12 and −0.023 at h16), a bank row
is 512 B instead of 128 B. The tables keep their size. Bank path ÷ table path at batch 1:

| | 2k | 8k | 32k | 128k | tables faster from |
|---|---|---|---|---|---|
| h16, PCIe | 0.48 | 0.77 | 1.66 | 1.52 | 13.9k |
| h16, GH200 | 1.22 | 1.52 | 1.70 | 1.52 | any |

h12 and h20 are within 0.06 of these. Their PCIe break-evens are 15.3k and 12.3k.

## 8. If it is built

- **Layout:** query-token-major ([t_i][layer][head][t_j]), pinned, on the NUMA node of the
  GPU that reads it. One token's rows are then a single block (25.7 MB at h16), with a
  1.6 MB slice per layer.
- **Loader:** a GPU kernel reads the block straight from host memory at base + t_i × stride
  and sets a ready flag per layer. It needs no host round trip and fits in a CUDA graph. A
  host-driven `cudaMemcpyAsync` would need t_i on the host first: a sync every step.
- **Attention kernel:**
  - the 100.6 KB row fits in one H100 SM's shared memory (up to 227 KB);
  - one lookup per position: `T[t_i, t_{j−1}]` is the previous position's value;
  - token ids are cached as uint16, since the vocab is below 65,536;
  - then the sink logit from its GPU vector, an online softmax and the V-cache reads.
- **What would settle it,** as a fourth system in P3:
  - a loader benchmark under a running decode, on LEM and on helios (the bandwidths here are
    spec-level);
  - distinct ids against context length, on long documents;
  - the precision replay.

## Sources and assumptions

- **Shapes:** `configs/_model/h_balanced/base.yaml` (vocab 50,304, padding GPT-NeoX's 50,277
  ids) and `configs/standard/ame_h{12,16,20}.yaml` (recipe v5: shift, sink, read gate
  `Aelem_sig`, `dff` = 256H).
- **Score path:** `src/core/ame.py` (`_mixed_qkv`, `_shift1`, `_attend_flex`,
  `horizon_ladder`).
- **Trained constants:** W&B `f61hxi18` (h12) and `apwaw6a9` (h16), from the per-layer
  readouts at the last step: `tau`, `alpha_2`, `horizon`, `sink_mass`.
- **Query-token distribution:** `token_counts.pt` of an AME h12 v5 run on LEM, 4,000,317,440
  tokens. The path is in the script's docstring.
- **Bandwidths, spec-level:**
  - H100 HBM3 3.35 TB/s, assuming the SXM part;
  - PCIe Gen5 x16 about 50 GB/s achieved, 64 GB/s peak;
  - GH200 HBM3 4.0 TB/s;
  - NVLink-C2C 450 GB/s per direction, peak.

  LEM's and entropy's GPU nodes are x86 hosts (Slurm, 2026-12-18), so their GPUs reach RAM
  over PCIe.
- **Design record:** `research/ame/ame.md` §1.2 and §4.3–§5 sketched the same idea for a
  1.3B config with d_head 128, value sums on the CPU and no sink. This note keeps the values
  on the GPU and uses v5.
