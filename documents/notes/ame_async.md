# AME: score tables in host RAM, read asynchronously at decode

**Status (2026-12-19): proposed. This is an analysis; nothing is built.** No AME decoder
exists yet (P3 in [ame_inference_plan.md](ame_inference_plan.md)). The question (Maciej,
2026-12-18): put every AME score table in CPU RAM. The moment token t_i is sampled, fetch
its scores by token id, so that they are on the GPU when each layer sums its values. The
model is AME recipe v5 (`configs/standard/ame_h{12,16,20}.yaml`). Every number below comes
from [`documents/scripts/ame_async_calc.py`](../scripts/ame_async_calc.py), except those
credited to [`ame_async.ipynb`](../scripts/ame_async.ipynb). That notebook times each layer
in turn, against the dense model of the same size, at h20–h40 and 1k–256k tokens of context:
banks in GPU memory, and tables in RAM with or without the banks (§9, added 2026-12-19). It
covers batches, top-k and prefill. Its appendix recomputes this note's h12–h20 comparisons with
the bank path. Since 2026-12-19 its table plans move only the scores a step needs (§5), and
its GPU arithmetic runs at 50% of the GPU's peak (Maciej). That moves prefill only: decode is
bound by memory.

## Verdict

| Hardware | Tables fit in RAM | Rows ready in time, batch 1 | Against scores from the banks, h16: GPU waits for the rows | … with the banks as a backup (§3; notebook) |
|---|---|---|---|---|
| LEM, entropy: H100 + PCIe Gen5 | h12 at 2 B; h16 at 1 B; h20 no | only from 33–41k tokens of context | 0.41× at 2k, 0.57× at 8k, 1.14× at 32k, 1.13× at 128k | 1.05× at 2k, 1.11× at 8k, 1.16× at 32k, 1.12× at 128k |
| helios: GH200 + NVLink-C2C | only h12 at 1 B, split over a node's 4 GPUs | yes, at any context (layer 0 aside) | 1.06× at 2k, 1.13× at 8k, 1.18× at 32k; 1.94× at 128k with top-k | 1.05× at 2k, 1.12× at 8k, 1.16× at 32k; 1.89× at 128k with top-k |
| either, batch 64, 2k of context | | no: the link is the limit | 0.07× (PCIe), 0.50× (GH200) | 1.09× (PCIe), 1.34× (GH200) |

- **The idea is sound for v5.** Every score depends only on token ids and distance. So all
  L layers' scores can be requested the moment t_i is sampled, and they are never stale.
  What decides the outcome is the link from RAM to the GPU.
- **On the PCIe hosts it gains little, and only by moving just the needed scores (§5), or
  with the fallback.**
  - If the GPU scores every layer whose scores are late from the banks (§3), and the host sends
    them by the fastest of three loaders (§5), decode is never slower than the bank path: 1.05×
    at 2k and 1.16–1.17× at 32k (h12–h20; notebook).
  - If the GPU waits for whole rows, decode is slower below 24–29k tokens of context (27–35k in
    the notebook, which also counts layer 0's wait). That is beyond what the current models
    reach: their flattest head reaches 8.1–8.7k tokens.
  - If it waits only for the needed scores, gathered by the CPU, it is slower only below 11k /
    3.0k / 1.8k tokens (h12 / h16 / h20; notebook).
  - (Corrected 2026-12-18: the first version said "slower" without this condition.)
- **Where it works (GH200, batch 1), the gain is small.** It removes only the score side of
  decode traffic, at most 19%. It is worth about 2× only together with top-k value reads at
  long context. And a GH200's CPU memory holds only h12.
- **Wider banks make it better.** With `bank_dhead` 256 it is 1.22–1.70× on GH200 at h16:
  the tables do not grow with the bank width, and the bank path does.

**Against the dense model of the same size** (dense v3, `configs/standard/dense_h20.yaml` and
the same shape rule at h24–h40; notebook, h20–h40, 1k–256k tokens of context, batch 1 unless
noted; above 1 AME is faster):

| | H100 + PCIe Gen5 | GH200 + NVLink-C2C |
|---|---|---|
| scores from the banks (A) | 0.86–0.98× | 0.86–0.98× |
| tables, banks as a backup (B) | level (within 0.5%) at h32–h40; 0.99× in the middle at h20–h24 | the same |
| tables only, no banks (E, §9) | 0.95–1.00× | 0.99–1.00× |
| h32, 2k, GPU memory full: A / B / E | 0.65× / 0.71× / 0.19× | 0.66× / 0.90× / 0.72× |
| top-k 2048, A: faster from / at 256k | 3.9–4.3k / 4.9–5.7× (h20–h32) | 3.9–4.3k / 4.5–5.7× |
| top-k 2048, B: faster from / at 256k | 2.2k / 8.3–9.4× (h20–h32) | 2.2k / 7.2–11.7× |
| top-k 2048, E: faster from / at 256k | 2.6–3.1k / 7.0–8.1× | 2.2–2.3k / 7.2–11.7× |
| E, time to the first token, 2k–8k prompts (50% MFU) | 0.020–0.044× | 0.089–0.20× |

- **Without top-k, AME decodes no faster than dense, whichever way it gets its scores.**
  - The two read the same weights and the same cache bytes per position: dense's K and V over
    H/2 heads, AME's V over H heads.
  - AME's scores come on top: the bank rows in every layer (A), or with the tables, bank rows
    in some layers or a wait for layer 0's scores (B, E).
  - So the tables bring AME level with dense (B at h32–h40, on both machines), and no further.
- **With top-k, AME is faster than dense from 2–4k tokens of context.** It picks its values
  from scores that need no keys, while dense must read every key.
  - The banks win from 3.9–4.3k tokens. There the context minus its distinct ids passes 2,048
    positions.
  - The tables win from 2.2k with the banks as a backup, and from 2.2–3.1k without banks.
  - At h40 an H100 has no room for the banks beside one sequence from 245k tokens, so A and B
    stop there.
- **Without banks, prompts are slow** (§9). E's first token comes 5.0–11× later than dense's on
  GH200 and 23–51× later over PCIe, for 2k–8k prompts, with the GPU's arithmetic at 50% of its
  peak.
- **No host we have holds these sizes' tables:** 1,883–7,534 GiB at 2 B per entry (h20–h40).
  The notebook's B and E assume a host that does.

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
- **Prefill from the tables is slow.** A 2k prompt needs the rows of its 1,138 distinct ids:
  16.5 / 29.3 / 45.8 GB, 0.33 / 0.59 / 0.92 s over PCIe. Reading only the 64-B lines that hold
  prompt ids, an h32 model's first token still comes after 111 ms on GH200 and 498 ms over
  PCIe, against dense's 17.8 ms at 50% of the GPU's peak (§9). From the banks, prefill runs with the training kernels, as
  fast as dense. So every plan but the bank-free one (§9) keeps the banks on the GPU.
  (Corrected 2026-12-19: this said "cannot".)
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
  - Waiting is quicker once layer 0's bank rows take longer to read than its rows take to
    arrive: on GH200 from about 32k tokens of context at h16. The notebook's plan B takes,
    for each layer, whichever ends the step sooner.
  - Without banks (§9), layer 0 always waits.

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

- **These ratios assume the GPU waits for every layer's rows.**
  - With the §3 fallback and the fastest loader (§5), the table path is never slower than the
    bank path. Over PCIe it is 1.05× at 2k, 1.10–1.11× at 8k and 1.16–1.17× at 32k, and
    1.37–1.46× at 128k with top-k (h12–h20; notebook appendix).
  - On GH200 the rows land in time, so the fallback changes nothing there.
  - The notebook's pipeline also counts the first-byte latency, layer 0's wait and the work
    after the last row lands. It puts the break-even of a GPU that waits for every whole row
    (plan E, §9) at 35k / 31k / 27k instead of the 28.7k / 26.3k / 23.7k above. Waiting only
    for the needed scores, gathered by the CPU (§5), moves it to 11k / 3.0k / 1.8k.
- **Without top-k the gain is capped at 19%,** the score side's share of the traffic. At
  long context the V-cache dominates: 32.8 KB per position at h16, as much as dense's K+V
  cache, and the tables do not touch it. The grouped layouts `gqa` and `gqka` (on `ame_main`
  since 2026-12-19) halve the V-cache but not the tables, so the score side's share grows
  there.
- **With top-k the tables pay off on GH200.** Reading only k = 2048 values per head makes
  the bank reads the larger cost, and the tables are worth 1.8–2.1× at 128k there.
  - Over PCIe, with whole rows, the link then sets the floor (0.51 ms per token at h16), so
    top-k does not help. Gathering only the needed scores (§5) lowers that floor: with top-k
    at 128k the notebook's B runs at 1.37–1.46× of the bank path over PCIe.
  - The model was not trained with top-k (`research/ame/ame.md` §5.1).

## 5. Batches, a GPU row cache, gathering on the CPU

- **Batches.** Rows are fetched per sequence, so the link caps throughput per GPU at any
  batch size:
  - 3,453 / 1,942 / 1,243 tokens/s over PCIe, 31,077 / 17,481 / 11,188 over C2C (h12 /
    h16 / h20);
  - at batch 64 and 2k of context, an h16 step takes 1.82 ms from the banks against
    3.66 ms with tables on GH200, and 2.18 ms against 32.95 ms over PCIe;
  - at batch 64, a GPU that waits for the rows wins only from about 4.5k (GH200) and 42k
    (PCIe) tokens of context;
  - with the §3 fallback and the fastest loader, batch 64 at 2k runs at 1.34× (GH200) and
    1.09× (PCIe), from the notebook (h16).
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
- **Gathering, timed** (notebook, since 2026-12-19). Memory is read in 64-B lines, so the CPU
  reads every line of t_i's rows that holds a context id: 531 of a row's 1,572 at 2k (34%), 66%
  at 8k, 94% at 32k (from the same token counts, columns in token-id order). That is 8.7 MB per
  token at h16 and 2k (34.8 MB at h32), read at 80% of the CPU's memory bandwidth (assumed
  100 GB/s per GPU on the x86 hosts).
  - At batch 1 those reads hide behind the GPU's layers, except layer 0's. The table plans then
    come within 0–5% of dense at h20–h40 over PCIe (§9).
  - At batch they do not: the reads are per sequence. At h32 and 2k they cap the bank-free plan
    at about 2,300 tokens per second per GPU over PCIe.
  - The GPU can read those lines itself, but over PCIe at 80% of 50 GB/s that is slower than the
    CPU. On GH200 it is the fastest way up to 8k; from 32k, whole rows are.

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

With `bank_dhead` 256 (an option on `ame_main` since 2026-12-19; −0.019 at h12 and −0.023 at
h16), a bank row is 512 B instead of 128 B. The tables keep their size. Bank path ÷ table path
at batch 1:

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

## 9. Without banks: every score from the tables

The design (Maciej, 2026-12-19): all of a head-layer's scores, every token id against every
token id, sit in RAM. The moment a token is known (sampled, or tokenized as part of a prompt),
every layer's scores are requested. They stream in layer order while the GPU runs the layers
before, and a layer starts once its scores have landed. No banks anywhere. This is plan E of
the notebook, at h20–h40 (h32 where one size is shown); all numbers here come from it.

Since 2026-12-19 the scores travel by the fastest of three loaders (§5): the GPU reads t_i's
whole rows; the CPU gathers the needed scores out of the 64-B lines that hold a context id; or
the GPU reads those lines itself. (Corrected 2026-12-19: the first version read whole rows,
25.7 MB per token at h16 of which 0.58 MB were needed, and put E at 0.29–0.99× of dense over
PCIe.)

Against the dense model of the same size (h20–h40; above 1 E is faster):

| | H100 + PCIe Gen5 | GH200 + NVLink-C2C |
|---|---|---|
| decode, batch 1 | 0.95–0.99× at h20, up to 0.98–1.00× at h40 | 0.99–1.00×; level from 62k / 43k / 17k (h20 / h24 / h32), everywhere at h40 |
| decode, h32, 2k: batch 16 / GPU memory full | 0.36× / 0.19× | 0.98× / 0.72× |
| decode, h32, 32k, GPU memory full: all values / top-k 2048 | 0.96× / 1.11× | 0.99× / 4.8× |
| decode, top-k 2048: faster from / at 256k | 2.6–3.1k / 7.0–8.1× | 2.2–2.3k / 7.2–11.7× |
| time to the first token: 2k / 8k / 32k / 128k / 256k prompts (50% MFU) | 0.023–0.044× / 0.020–0.035× / 0.041–0.057× / 0.20–0.23× / 0.55–0.61× | 0.105–0.20× / 0.092–0.16× / 0.22–0.30× / 1.14–1.30× / 1.75–1.82× |
| h32, 2k: ms per token; ms to the first token | 1.364 (dense 1.344); 498 (dense 17.8) | 1.129 (dense 1.125); 111 (dense 17.8) |

- **Decode, batch 1: within 0–5% of dense, never ahead without top-k.**
  - On GH200, within 1%. The scores of layer 1 onward land while the layer before runs (§3).
    Only layer 0 waits: 3–5 µs per token (h20–h40).
  - Over PCIe, the CPU gathers the needed scores up to 32k. At h32 and 2k it reads 34.8 MB of
    lines per token from its memory and sends 2.3 MB of scores; that hides behind the layers.
    Whole rows (103 MB per token) would take 2.16 ms, against dense's whole step of 1.34 ms.
  - Dense reads the same weights and cache bytes, and has no wait.
- **Batches.** Each sequence needs its own scores, so the host side caps E's throughput. At h32
  and 2k with GPU memory full: 2,275 tokens per second per GPU over PCIe (the CPU's line reads)
  and 10,086 on GH200, against dense's 11,756 and 14,037.
  - At 32k the value reads outweigh the scores: 0.96× (PCIe) and 0.99× (GH200) of dense with GPU
    memory full.
  - With no banks, E fits as many sequences as dense.
- **Top-k.** E is faster than dense from 2.2–2.3k tokens of context on GH200 and 2.6–3.1k over
  PCIe. At 256k it runs at 7.2–11.7× on GH200, as fast as B, and at 7.0–8.1× over PCIe, where the
  CPU's line reads hold it at 1.43 ms per token (h32).
- **Prefill is where E loses most.**
  - Every distinct prompt id needs its scores in every head-layer. A 2k prompt holds 1,138
    distinct ids; at h32 their whole rows are 117 GB. The 64-B lines that hold prompt ids are 34%
    of that, 94% at 32k.
  - The loader starts at tokenization, and the GPU still waits: the link, or the CPU's memory,
    moves the scores more slowly than the GPU computes the layers.
  - At h32 a 2k prompt's first token comes after 111 ms on GH200 and 498 ms over PCIe. Dense
    takes 17.8 ms, with the GPU's arithmetic at 50% of its peak. For 2k–8k prompts E takes
    5.0–11× (GH200) and 23–51× (PCIe) dense's time.
  - The same transfer caps a GPU at about 9 (GH200) or 2 (PCIe) such prompts per second. Dense
    allows about 56. A queue ahead of the GPU hides one prompt's wait, not the bandwidth.
  - Moving only the needed entries would take 2.65 GB at h32 and 2k: 53 ms over PCIe, 5.9 ms over
    C2C, a third of dense's 17.8 ms. But memory is read in 64-B lines, and the prompt's 1,138 ids
    sit on 531 different lines of each row, so the reads are 15× larger.
  - Per layer, against dense's whole layer (its q, k and v projections, q·k, the value sums, the
    output projection and the FF; the notebook's one-layer chart, h32): moving every score of the
    causal triangle would take 0.54× as long at 2k, 1.8× at 8k and 4.4× at 32k over C2C, and
    4.8× / 16× / 40× over PCIe. With the 64-B reads E's layer takes 6.2× / 7.7× / 3.7× as long
    on GH200 and 28× / 35× / 20× over PCIe.
  - On GH200, very long prompts turn it around: E is faster than dense from 105–117k tokens
    (1.75–1.82× at 256k). Dense's q·k grows as n², and E has none.
- **Memory.** The tables take 1,883 / 2,712 / 4,821 / 7,534 GiB at 2 B per entry (h20 / h24 /
  h32 / h40). None fits our hosts (§2): an x86 node has 956 GiB, a GH200 about 120 GiB. The GPU
  holds only the scores in flight.
- **Verdict.** Moving only the needed scores, E decodes within 0–5% of dense at batch 1 (within
  1% on GH200), and faster with top-k. Its costs are elsewhere: prompts start 5.0–51× later
  (2k–8k), batches over PCIe are capped by the CPU's line reads, and no host we have holds its
  tables. Keeping the banks on the GPU as a backup (plan B) costs 5.15–20.6 GB at h20–h40. B is
  never slower than E, is level with dense at h32–h40, and prefills as fast as dense.

## Sources and assumptions

- **Shapes:** `configs/_model/h_balanced/base.yaml` (vocab 50,304, padding GPT-NeoX's 50,277
  ids) and `configs/standard/ame_h{12,16,20}.yaml` (recipe v5: shift, sink, read gate
  `Aelem_sig`, `dff` = 256H). The notebook's h24, h32 and h40 follow the same shape rule;
  only h24 has a config (`configs/_model/h_balanced/h24.yaml`).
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
- **Per-layer pipeline, the dense baseline and the other storage plans:**
  [`documents/scripts/ame_async.ipynb`](../scripts/ame_async.ipynb).
  - Its charts measure A, B and E against dense at h20–h40 and 1k–256k tokens of context; h12
    and h16 were left out as too small (Maciej, 2026-12-19). Its appendix recomputes this
    note's comparisons with the bank path at h12–h20; the numbers against the bank path quoted
    here are there.
  - It also covers the banks in RAM, with the scores made either by the CPU (C) or by the GPU
    from rows read over the link (D), in a section of their own, off the charts.
  - Against the bank path at h20–h40, neither pays off over PCIe: C is ahead by at most 3%,
    below 1.2–2.2k tokens of context. On GH200 both are ahead by at most 11%, up to 6.2–34k
    tokens and again from 79–177k.
  - Against dense, neither is ever faster without top-k.
  - Since 2026-12-19 it also has the bank-free plan E (§9), in place of "B wait", which still
    scored layer 0 from the banks. Plan B picks rows or banks per layer, exactly, so it is never
    slower than A or E.
  - B and E take the fastest of three loaders (§5, §9). Scattered 64-B reads are assumed to
    run at 80% of the bulk bandwidth: a 64-B PCIe completion is about 73% payload.
  - Its section 6 times prefill at 50% of the GPU's peak (989 TFLOP/s, dense bf16, spec; the
    50% is assumed, Maciej 2026-12-19), with the 64-B lines of a row that a prompt touches, from
    the same token counts. It also charts one layer: dense's whole layer against E moving that
    layer's scores.
  - At decode the GPU's arithmetic at 50% of its peak takes at most 48% of a step's memory time
    (an upper bound, checked in the notebook), so memory sets the pace and the decode numbers do
    not depend on it.
- **Design record:** `research/ame/ame.md` §1.2 and §4.3–§5 sketched the same idea for a
  1.3B config with d_head 128, value sums on the CPU and no sink. This note keeps the values
  on the GPU and uses v5.
