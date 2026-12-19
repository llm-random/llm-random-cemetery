# Context extension of AME and dense: plan and record

**Status (2026-12-19): in progress, S5–S7.** S0–S4 are done (R0–R4). AME starts every 8k run with its slopes rebuilt and τ as trained, at h16 too; dense extends with ABF. The best LRs are 2⁻⁹ for `gqa` and 2⁻⁸ for dense, and the layout is `gqa` (Decisions log). At h12, `gqa` gains about a third as much from the 8k context as dense (R = 0.34), which triggers S7. The h12 controls show that most of AME's gain comes from the rebuilt ladder, while all of dense's comes from the 8k rows. S5c is done: the best h16 LRs are 2⁻¹⁰ for `gqa` and 2⁻⁹ for dense, and at h16 `gqa` gains about a quarter as much as dense (R = 0.23). Training now: S5d's AME control at h16 and S7's from-scratch runs. S6's 32k data is built, but its condition (c) fails. Maciej asked for this plan on 2026-12-19 and starts it with a `/goal`. The agent works through [the plan](#the-plan) stage by stage, writes every result into [Records](#records) and keeps this status line current. The h12 layout test planned on 2026-12-16 in [ame_inference_plan.md](ame_inference_plan.md) (phase P2) is stage S3 here; that doc now points here.

## Summary

Filled in S8. Every number carries its source: a W&B id, a job id or an export path.

| Question | Answer | Evidence |
|---|---|---|
| Q1. After an extension, does AME use the context beyond 2k as well as dense does? | | |
| Q2. Which AME layout extends best? | | |
| Q3. What does the extension cost at 2k? | | |
| Q4. What can AME's attention not do at long range that dense can? | | |
| Q5. Does the picture hold at h16, and from 8k to 32k? | | |

## The question

- **Maciej, 2026-12-15:** extend the context of the AME and dense models, compare how their attention handles it, then evaluate them on long-context and attention-demanding tasks. The AME layout (`mha`, `gqka` or `gqa`) is still open.
- **Maciej, 2026-12-19:** an extensive plan that an agent follows to the end, keeping its notes here. More training, or training from scratch, is fine where the extension needs it.

| | Question | Answered by |
|---|---|---|
| Q1 | After an extension, does AME use the context beyond 2k as well as dense does? | gain from context, far copies, loss by position (S3–S5) |
| Q2 | Which AME layout extends best: `mha`, `gqka` or `gqa`? | S3–S4 at h12; S5 at h16 when the h12 result needs it |
| Q3 | What does the extension cost at short range? | held-out loss at 2k and downstream `fast`, against controls trained on the same tokens in rows of 2k (S4, S5) |
| Q4 | What can AME's attention not do at long range that dense can? | the probes (S2, S4, S5) |
| Q5 | Does the picture hold at h16, and from 8k to 32k? | S5; S6 if its trigger holds |

## Decisions already taken

The agent does not reopen these.

| Decision | Why, source |
|---|---|
| Start from the best models already trained at 2k ([below](#starting-models)). Pretraining happens only where a stage says so: S5a, S7 | Maciej, 2026-12-19 |
| The AME candidates are `mha` (recipe v5, the standard), `gqka` and `gqa`. On a tie, `gqa` | `gqa` has the same cache as `gqka`, half its K bank, and 2% (h12) to 6% (h16) less time per step (plan of 2026-12-16) |
| Dense is recipe v6: the read gate Aelem_sig that AME has had since v5, the FF narrowed to pay for it (dff 2816 at h12, 3744 at h16), LR 2⁻⁷ | Maciej, 2026-12-19: dense runs the gate too, so that the two standard models stay alike (`configs/standard/dense_h12.yaml`, "Recipe v6"). The v6 recipe is that of `mn4us9qy` (h12) and `doma3i9b` (h16) |
| All training and evaluation run on LEM. Entropy is used only to copy files out | paper numbers come from one cluster; entropy's lifetime GPU budget had about 836 GPU-h left on 2026-12-15 |
| Every extension trains on 1B tokens: 954 steps of 1,048,576 tokens, at every size and length | a quarter of h12's pretraining. In a study of 26 dense 7–8B models, the gaps between architectures stayed about the same from 1B to 50B tokens of extension ([arXiv 2608.10296](https://arxiv.org/abs/2608.10296)) |
| LR n means 2⁻ⁿ. A grid is n±1 around its centre; a best LR on the grid's edge gets one more step past it | the LR convention |
| No document mask | rejected 2026-11-21 |
| Out of scope: h20 (there is no v5 or best-LR model, and a 16B-token pretraining costs about 50 GPU-h per model); the 4× wide banks (`bank_dhead` 256: twice the step time, not the standard); dense v3 without the gate (`pc13v40d`, `ykvdysy0`), which v6 replaced | this plan |

## The models

### Starting models

All were trained at 2k (`sequence_length` 2049) with seed 123 and scored on the current held-out set. `<C>` is LEM's cemetery, `/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery`. The paths come from W&B (`full_save_checkpoints_path`); the LEM ones were listed on LEM on 2026-12-19.

| Size | Model | W&B | Trained on | LR | `final_ce` | Final checkpoint (format) | Export |
|---|---|---|---|---|---:|---|---|
| h12 | AME `mha` (v5) | `f61hxi18` | entropy, 1 GPU | 2⁻⁸ | 3.1211 | h100a `/storage_nvme_3/mstefaniak/ame_gate_h12/Aelem_sig/47297/0/step_3814` (torch.save, v1 bank sidecar) | h100a `/storage_nvme_3/mstefaniak/ame_gate_h12/Aelem_sig/export/47297/0/step_3814` |
| h12 | AME `gqka` | `oqir5gzy` | LEM, 1 GPU | 2⁻⁸ | 3.1465 | `<C>/kv_ame_gqka_h12_lr8_v5_2026-12-15_20-32-10/checkpoint/6609553/0/step_3814` (DCP, v2 sidecar) | the same run folder, `export/6609553/0/step_3814` |
| h12 | AME `gqa` | `0tr5d8zk` | LEM, 1 GPU | 2⁻⁸ | 3.1289 | `<C>/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/checkpoint/6609552/0/step_3814` (DCP, v2 sidecar) | `export/6609552/0/step_3814` |
| h12 | dense v6 (gated) | `mn4us9qy` | LEM, 1 GPU | 2⁻⁷ | 3.0283 | `<C>/gate_dense_h12_Aelem_sig_lr7_v3_2026-12-02_21-41-16/checkpoint/6493100/0/step_3814` (torch.save) | `export/6493100/0/step_3814`, with its downstream scores |
| h16 | AME `mha` (v5) | `apwaw6a9` | entropy, 4 GPUs | 2⁻⁸ | 2.8516 | h100a `/storage_nvme_3/mstefaniak/ame_gate_h16/Aelem_sig/47395/0/step_7629` | h100a `/storage_nvme_3/mstefaniak/ame_gate_h16/Aelem_sig/export/47395/0/step_7629` |
| h16 | AME `gqka` | `v9310pxn` | LEM, 4 GPUs | 2⁻⁸ | 2.8594 | `<C>/kv_ame_gqka_h16_lr8_v5_4gpu_2026-12-15_20-32-45/checkpoint/6609555/0/step_7629` (DCP ×4, v2 sidecars) | `export/6609555/0/step_7629` |
| h16 | AME `gqa` | `8qox0xs1` | LEM, 4 GPUs | 2⁻⁸ | 2.8750 | `<C>/kv_ame_gqa_h16_lr8_v5_4gpu_2026-12-15_20-31-34/checkpoint/6609554/0/step_7629` (DCP ×4, v2 sidecars) | `export/6609554/0/step_7629` |
| h16 | dense v6 (gated) | `doma3i9b` | entropy, 4 GPUs | 2⁻⁷ | 2.7891 | h100a `/storage_nvme_3/mstefaniak/ame_gate_dense_h16/lr7/51237/0/step_7629` | not copied: S5a trains its twin on LEM |

- **At 2k, AME v5 trails dense v6 by `final_ce`:** +0.093 at h12 (`f61hxi18` − `mn4us9qy`) and +0.063 at h16 (`apwaw6a9` − `doma3i9b`). On the eight downstream question tasks the two are level; on LAMBADA AME is 9.5 points behind at h12, and 10.8 at h16 against ungated dense until `doma3i9b` is scored ([downstream_tasks.md](downstream_tasks.md), 2026-12-19).
- **h12** runs on the four models above. `f61hxi18`'s checkpoint and export are copied to LEM in S0. Every h12 model but `f61hxi18` was trained on LEM.
- **h16:** the AME–dense pair must also be pretrained on one cluster. Dense v6 at h16 exists only on entropy, so S5a trains it again on LEM. If `mha` is the layout chosen, S5a also trains `mha` again on LEM, at h16 and at h12. `apwaw6a9` and `doma3i9b` are not copied.

### What a longer context changes

**AME** scores a pair of positions by token ids and distance alone:
`s_ij = τ_h·(α₁·q[t_i]·k[t_j] + α₂·q[t_i]·k[t_{j−1}]) − m_h·(i − j)`. There is no position embedding to stretch. Two things limit how far it reaches:

1. **The slopes come back from the checkpoint.** The layer builds its slopes `m_h` from `common.sequence_length`: horizons τ_init/m from 16 tokens to 4× the context, geometric, with τ_init = 8 (`horizon_ladder` in `src/core/ame.py`). They are a persistent buffer, so an 8k model that loads 2k weights silently gets the 2k slopes back, and its farthest heads fade out beyond 2k.

   | Ladder | Horizons of the heads, in tokens | Heads reaching 2,048 or more | 8,192 or more |
   |---|---|---|---|
   | h12, 2k | 16, 28, 50, 88, 155, 273, 481, 848, 1,495, 2,636, 4,648, 8,196 | 9–11 | 11 |
   | h12, 8k | 16, 32, 64, 128, 256, 512, 1,024, 2,048, 4,096, 8,193, 16,386, 32,772 | 7–11 | 9–11 |
   | h12, 32k | 16, 36, 82, 187, 424, 961, 2,181, 4,948, 11,226, 25,468, 57,778, 131,076 | 6–11 | 8–11 |
   | h16, 2k | 16, 24, 37, 56, 84, 128, 194, 294, 446, 676, 1,024, 1,553, 2,353, 3,567, 5,407, 8,196 | 12–15 | 15 |
   | h16, 8k | 16, 27, 44, 74, 122, 203, 338, 562, 934, 1,552, 2,581, 4,290, 7,132, 11,857, 19,713, 32,772 | 10–15 | 13–15 |
   | h16, 32k | 16, 29, 53, 97, 177, 323, 588, 1,072, 1,956, 3,566, 6,502, 11,856, 21,619, 39,422, 71,884, 131,076 | 9–15 | 11–15 |

2. **τ cannot grow enough during the extension.** τ is learned at the backbone LR, without weight decay. Adam moves a parameter by about one LR per step, and at 2⁻¹⁰ the LRs of 954 steps (50 of warmup, cosine to 10%) add up to about 0.5. τ is initialized at 8, so the whole extension can move it by about a sixteenth of that. A copy head reaches further when τ is larger, so the extension raises τ at the start.

**How far a copy head reaches.** A copy head finds where the current token occurred before and reads the token that followed it there. It is the main way we know for AME to use something far back. The table shows how much of its attention a copy head gives the right place (the position after the only earlier occurrence of the token) in 8k of context. It covers one far copy head each from the h16 and h12 AME v4 baselines, on 12 books, computed from token ids and distances with no training (2026-12-16):

| Slopes and τ | h16: 1–2k back | 2–4k | 4–8k | h12: 1–2k back | 2–4k | 4–8k |
|---|---:|---:|---:|---:|---:|---:|
| as trained at 2k | 21% | 7% | 0.6% | 5% | 0.6% | 0.0% |
| slopes rebuilt for 8k | 20% | 15% | 9% | 9% | 5% | 1.2% |
| rebuilt, τ × 1.25 | 47% | 39% | 26% | 19% | 12% | 3.7% |
| rebuilt, τ × 1.5 | 66% | 60% | 47% | 30% | 21% | 8.2% |

**The three h12 AME models**, read from their exports on a CPU (2026-12-16):

| h12 | `mha` | `gqka` | `gqa` |
|---|---|---|---|
| Key heads / value heads | 12 / 12 | 12 / 6 | 6 / 6 |
| Cache per token, bf16 (dense: 18 KiB) | 18 KiB | 9 KiB | 9 KiB |
| K bank, bf16 | 0.93 GB | 0.93 GB | 0.46 GB |
| Paired loss gap to `mha` at 2k, h12 / h16 | | +0.029 / +0.007 | +0.014 / +0.021 |
| Copy heads reaching 2k or more, with 2k slopes / 8k slopes | 1 / 5 | 2 / 3 | 1 / 4 |
| Match score of the strongest one that reaches 2k now | 5.5 | 8.4 | 7.0 |

- A head counts as a copy head when |α₂| > |α₁| and its match score, τ·α₂·cos(q[t], k[t]), is above 2.5 in size, averaged over 256 frequent token ids or over 256 rarer ones.
- A stronger match carries further: the h16 head of the reach table scores 7.5, the h12 head 4.6.

**Dense** uses RoPE with base 10,000 and no frequency scaling (`rope_scale_freqs: false`, `configs/_model/h_balanced/base.yaml`). Its sin/cos tables are non-persistent buffers built from `sequence_length`, so an 8k model loading 2k weights gets tables for 8k. Past position 2,047, though, it meets rotation angles it never saw. The three standard ways to adapt RoPE each have one knob, set here for 2k → 8k:

| Method | What it does | Setting |
|---|---|---|
| Position interpolation (PI) | divides every frequency by s | `rope_scaling: {type: linear, factor: 4}` |
| NTK-by-parts (Llama 3.1's rule; YaRN without its temperature) | divides the low frequencies (wavelength above 2,048) by s, keeps the high ones (below 512), with a smooth ramp between | `rope_scaling: {type: llama3, factor: 4, original_max_position_embeddings: 2048, low_freq_factor: 1, high_freq_factor: 4}` |
| ABF, a larger base | base 10,000 → 500,000 | `rope_base: 500000` |

- **The two ramps differ.** Llama 3.1's keeps the wavelengths below L/4 (512 here) and divides those above L (`high_freq_factor` 4, `low_freq_factor` 1). YaRN's keeps only those below L/32 (β = 32) and divides those above L (α = 1) ([arXiv 2309.00071](https://arxiv.org/abs/2309.00071)). The plan tests Llama 3.1's, whose four numbers are a standard config.
- **YaRN also sharpens attention,** multiplying the logits by (0.1 ln s + 1)², 1.30 at s = 4. The dense model has a QK-norm with a learned τ, so this is left to training.
- **The gate does not interact with any of them.** Dense v6's read gate multiplies the attention output by sigmoid(W_A x), which carries no position.

## The recipe

### Extension runs

Everything not listed is the starting model's own 2k config.

| Setting | 8k (S3, S5) | 32k (S6) | Why |
|---|---|---|---|
| `common.sequence_length` | 8193 | 32769 | the model sees 8,192 or 32,768 tokens |
| `common.batch_size`, rows per step | 128 | 32 | 1,048,576 tokens per step, as in pretraining |
| Micro-batch, `gradient_accumulation_steps` | h12, 1 GPU: 8 rows, 16. h16, 4 GPUs: 4 rows per GPU, 8 | h16, 4 GPUs: 1 row per GPU, 8 | as many tokens per micro-batch as in pretraining: 65,536 per GPU at h12, 32,768 at h16 |
| `trainer.n_tokens_b` (with `n_steps: null`) | 1, so 954 steps | 1, so 954 steps | |
| Start | `trainer.checkpoint.load.path`: the start model's final checkpoint; `only_weights: true`, so a new AdamW; `training_state_filename: null`, so step 0 and a W&B run of its own (with it, the run would take the start model's step 3815 and its W&B id) | the S5 8k run's final checkpoint | |
| AME | `load.rebuild_slopes: true`; `load.far_tau_scale`: S2's choice; `load.far_tau_min_horizon: 2048` | rebuilt for 32k; the τ factor from S6's screen; `far_tau_min_horizon: 8192` | the two limits above |
| Dense | the RoPE method S3 picks | the same method, set for 32k: factor 16 for PI and NTK-by-parts, base 2,000,000 for ABF | |
| `trainer.learning_rate` | AME: 10, grid 9–11, banks at 4× (`bank_lr_ratio` 4). Dense: 9, grid 8–10 | the 8k run's best | a quarter of each family's pretraining peak (2⁻⁸ for AME, 2⁻⁷ for dense), 2.5× the LR pretraining ended at. Published extensions of 7B and 8B models used 1e-5 to 2e-5 (PI, YaRN, Code Llama, ProLong); 2e-5 is a fifteenth of the 3e-4 that LLaMA 7B and Llama 2 7B were pretrained at. No study of the extension LR at 1B or below was found. Ours are small models trained on few tokens per parameter, and no AME run has started from a trained model before, so the grid is needed, and the edge rule follows the loss down to a sixteenth of the peak |
| Schedule | `trainer.scheduler.warmup_steps: 50`, then cosine to 10% | the same | |
| Weight decay, clipping | 0.1 (banks and τ exempt), 1.0 | the same | as in pretraining |
| Training rows | the pattern long, long, packed: 2/3 windows inside one document of 8,193 tokens or more, 1/3 packed as in pretraining ([Data](#data-the-long-rows)) | the same, with documents of 32,769 or more | |
| `train_dataloader.dataset.seed` | 124 | 125 | other rows than the pretraining's, the same in every run of a stage, so the runs pair |
| `eval_dataloader.dataset.max_samples` | 2048 (16.8M tokens) | 512 (16.8M tokens) | this `final_ce` is on packed rows of 8k or 32k and does not compare with a 2k one |
| Checkpoints | `save.path: checkpoint`, `export_path: export`, `interval: -1`; `resume: null`, `requeue: false` | the same | a run lasts 1–3 h; one that fails starts again |
| `downstream.tasks` | `fast` | `fast` | the short-context cost; LAMBADA is where AME trails dense most |
| GPUs | h12: 1. h16: 4, with FSDP2 and `mem_parallel_size` 4 for AME, as in pretraining | h16: 4 | the pretraining's precision path |
| Slurm `time` | twice the estimate in [Budget](#budget) | | |
| W&B | project `nano-ame`; name `ext8k_<family>_<variant>_h<H>_lr<n>`, e.g. `ext8k_ame_gqa_h12_lr10`, `ext8k_dense_abf_h12_lr9`; tags `ctx_extend`, `ext8k`, plus the start model's tags | `ext32k_…`, tag `ext32k` | |

### Controls: the same tokens in rows of 2k

A control trains the start model on exactly the extension's tokens, cut into rows of 2k. It tells what comes from more training on long documents and what from the longer rows.

| Setting | Value |
|---|---|
| `common.sequence_length`, `common.batch_size` | 2049, 512 (1,048,576 tokens per step) |
| Rows | the extension's own stream of 8,193-token rows, each cut into four rows of 2,049 tokens (`[0:2049]`, `[2048:4097]`, `[4096:6145]`, `[6144:8193]`): dataset option `split_rows: 4` |
| Start, LR, schedule, seed, steps | as in the extension run it controls; AME keeps its 2k slopes and τ (no `rebuild_slopes`, no `far_tau_scale`); dense keeps plain RoPE |
| W&B name, tags | `ctl2k_<family>_<variant>_h<H>_lr<n>`; `ctx_extend`, `ctl2k` |

## Data: the long rows

- **Why:** FineWeb-Edu's documents are short. With pretraining's packing, 11% of the positions in an 8k row have more than 2k tokens of their own document behind them; with 2/3 of the rows taken inside long documents, 54% (simulated 2026-12-16). In a sample of 45,103 documents, those of 8,193 tokens or more were 0.9% of the documents and held 12% of the tokens. The long documents are taken from FineWeb-Edu itself, so the mix of domains stays the pretraining's.
- **The literature agrees on both choices:** keep the mix of domains, and upsample long documents within it, without training on them alone.
  - ProLong ([arXiv 2410.02660](https://arxiv.org/abs/2410.02660), §3.2) did best with 60% long and 40% short data, and found that "training only on long data hurts long-context performance".
  - Fu et al. ([arXiv 2402.10171](https://arxiv.org/abs/2402.10171)) raised the share of sequences longer than 4K from about 30% to about 70% within each domain, keeping the domains' shares; upsampling one domain alone hurt the others. They found "500 million to 5 billion tokens are enough".
  - Our 2/3 long rows and 1B tokens are within both.
- **The builder, `scripts/build_long_docs.py`,** runs as a CPU job on LEM (`plgrid-lem-cpu`). For a length T (8,193; 32,769 in S6):
  - **Train windows.** It reads the rows of the train split (holdout `train`, the same cut as the trainer's), R rows from each of the 64 segments, with R set so that 110% of the windows needed are found. Each segment's scan starts at the middle of its train rows. The pretraining loader reads its shards from their start, and 4–8B tokens are a small fraction of one shard per loader worker, so no pretraining run reached the middle. A cheap filter on characters comes first (keep a document of at least 2T characters; FineWeb-Edu has about 4.5 characters per token), then exact tokenization as in training: GPT-NeoX, the text plus `<|endoftext|>`. Every document of T tokens or more gives one window of T tokens at a random offset (seed 124), and the windows are shuffled (seed 124). Needed: 954 × 128 × 2/3 = 81,408 windows at 8k; 954 × 32 × 2/3 = 20,352 at 32k.
  - **Eval windows.** All 262,144 held-out rows (holdout `eval`): every document of T tokens or more gives one window, from the document's start. About 2,300 are expected at 8k.
  - **Output** in `<D>/data/` (`<D>` = `/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend`): `long_train_<T>.u16` and `long_eval_<T>.u16`, row-major `uint16` arrays of shape `[windows, T]` (the vocabulary's largest id is 50,276), each with a `.json` beside it: rows scanned per segment, documents and windows found, the seeds, the code commit and the census below.
  - **Census,** recorded in R0: of the documents scanned, the share and the token share of those with at least 2,049, 4,097, 8,193, 16,385, 32,769 and 65,537 tokens.
- **Mixing them in:** two options of `FineWebEduDataset`.
  - `long_rows: {path: <long_train file>, pattern: [true, true, false]}`. Row r of a worker's stream, before the per-GPU stride, is a long row when `pattern[r % 3]`, otherwise the packer's next row. Worker w of W takes the long windows w, w + W, w + 2W, … in file order.
  - `split_rows: k`, for the controls: every row of k·(L−1)+1 tokens, long or packed, becomes k rows of L tokens.
  - Unset, the stream is today's, bit for bit.
- **The invariants, each a test:**
  - no long window is used twice in a run;
  - a step's rows are the same at 1 and 4 GPUs, with `num_workers` 2 as always;
  - every step has 2/3 long rows, to within one row;
  - `split_rows: 4` gives the 8k stream's tokens, in order, in rows of 2,049;
  - with neither option set, the stream equals today's (a pinned hash).

## Measures

### The long-document eval set

The windows of `long_eval_8193.u16` (`long_eval_32769.u16` in S6): one per held-out document of at least T tokens, from its start, so x₀ … x₈₁₉₂ at 8k. The targets are the last 1,024 tokens of the window, x₇₁₆₉ … x₈₁₉₂. With all 8,192 inputs, target x_t has t tokens of its own document behind it: 7,169–8,192.

| Measure | Definition | Role |
|---|---|---|
| **Loss at 8k** | the mean loss on the targets, inputs x₀ … x₈₁₉₁ | decides |
| **Gain from context** | the loss on the same targets with only the inputs x₆₁₄₄ … x₈₁₉₁ (2,048 tokens, so 1,025–2,048 tokens of context, within any 2k model's training length), minus the loss at 8k | decides. It compares a model with itself, so most of the luck of its pretraining drops out |
| **Far copies** | the gain on the targets x_t whose pair (x_{t−1}, x_t) occurs earlier in the window, but only ending at some j ≤ 6,144 (so not wholly inside the short pass's inputs) and at no j in [6,145, t−1] | decides: what a copy head can still bring, and what shared keys or values could break |
| **Near copies** | the gain on the targets whose pair also ends at some j in [6,145, t−1], inside the short pass's inputs | a check: it should be about 0 |
| **Loss by position** | the mean loss with all inputs, in bins of the input position p (target x_{p+1}): [0, 256), [256, 1k), [1k, 2k), [2k, 4k), [4k, 8k); at 32k also [8k, 16k), [16k, 32k) | shows whether the loss keeps falling with position |
| **Loss at 2k** | the standard held-out set (8,192 rows of 2,049) scored by the model as extended: `eval_context.py --holdout2k` | the cost at short range, against the start model and the control |
| **Downstream `fast`** | the eight tasks of `downstream.tasks: fast`, run by each job after training | the cost at short range |

At 32k the same with the targets x₃₁₇₄₅ … x₃₂₇₆₈: inputs from x₃₀₇₂₀ for the gain over 2k, from x₂₄₅₇₆ for the gain over 8k, and far copies counted before x₂₄₅₇₆.

### The probes

Generated by `scripts/eval_probes.py` with fixed seeds. P1 and P2 are set in held-out text: their filler is taken from the long eval windows. P3 uses the published filler. The **cue pool** is the token ids seen at least 10,000 times in pretraining, by `0tr5d8zk`'s `token_counts.pt` (every h12 run saw the same data). A probe sample uses only pool ids that do not occur anywhere in its filler.

| Probe | Construction | Scored | What it tests |
|---|---|---|---|
| **P1, copy at distance** | 32 distinct pool ids S, planted in the filler so that S ends d tokens before the context's end; the context ends with S again, and the last 16 tokens of that repeat are the targets. d ∈ {256, 1,024, 2,048, 4,096, 7,168} at 8k; also 15,360 and 30,720 at 32k. 100 samples per d | top-1 accuracy and mean log-probability of the 16 targets | reach. Every cue is unique in the context, so AME's copy heads can solve it |
| **P2a, recall, one-token keys** | 16 pairs `a_i v_i` (distinct pool ids) in the filler: the queried pair j with its value `v_j` exactly d tokens before the target, the other 15 at random positions; the context ends with `a_j` and the target is `v_j`. d as P1, 100 samples per d | accuracy of the most likely of the 16 values (chance 1/16) and log-probability of `v_j` | recall at distance with unique keys: AME can solve it |
| **P2b, recall, two-token keys sharing their last token** | as P2a, with pairs `a_i b v_i`, where b is one pool id shared by all 16 pairs; the context ends with `a_j b` | as P2a | AME's attention cannot pick the pair: at b, its scores depend on b, the earlier token ids and the distances, never on `a_j`, because a query is the current token's bank row. It can succeed only by reading all pairs at once and sorting them out in the MLP. Dense's query can carry `a_j` |
| **P3, passkey** | The format of Mohtashami & Jaggi ([arXiv 2305.16300](https://arxiv.org/abs/2305.16300), §4.2): five parts joined by `\n`. (1) `There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you about the important information there.` (2) Filler. (3) `The pass key is {k}. Remember it. {k} is the pass key.` (4) Filler. (5) `What is the pass key? The pass key is`. The filler is `The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.` repeated, split between (2) and (4) by the depth and cut to the context length. k is a random integer from 1 to 50,000. Contexts of 2k, 4k and 8k (16k and 32k in S6), the key at depths 10%, 30%, 50%, 70% and 90%, 20 samples per cell | a hit when the first integer in the greedy continuation (up to 8 tokens) equals k, as in the paper; also the mean log-probability of k's tokens after the prompt, which still ranks models that never hit | the task the literature reports, for comparison |

### When a difference counts

- Every comparison pairs two models on the same windows or samples. `scripts/context_tables.py` gives the mean of a difference with a 95% CI from a bootstrap over documents (2,000 resamples, seed 0); for the loss at 2k, over the 8,192 held-out rows, whose per-row losses `eval_context.py --holdout2k` keeps.
- **Losses** (at 8k, at 2k): a difference counts when it exceeds 0.022 (AME's seed band at h12) and its CI excludes 0.
- **Gains and far copies:** no seed band is known. A difference counts when its CI excludes 0 and it exceeds the *LR band*: the difference in the same measure between the two best LRs of `gqa` at h12 (for AME) or of dense at h12 (for dense; for a comparison of the two families, the larger band).
- **Probes:** accuracy with a Wilson 95% interval, over the samples (P1's 16 targets of a sample are not independent, so its interval takes n = 100 samples, not 1,600 targets). A model *passes* at distance d when its accuracy is at least 0.5.

## The plan

The stages run in order. Within a stage, independent runs are submitted together. A stage's records are written, and the doc committed, before the next stage starts.

### S0. Inventory and copies (no GPU)

1. Make the worktree: `git -C /home/maciej/code/nano worktree add /home/maciej/code/nano-ctx-extend -b ctx_extend ame_main`.
2. Copy `f61hxi18`'s final checkpoint and its export to LEM, to `<D>/start/f61hxi18/checkpoint` and `<D>/start/f61hxi18/export`:
   - on entropy, a CPU-only job on h100a (no `--gres`; `/storage_nvme_3` is mounted only there) copies both folders into `~/xfer/f61hxi18`. Check `/home`'s quota first: 120 GB, about 86 GB used on 11-28; the two folders are about 17 GB;
   - stream them through this machine in one session: `ssh entropy 'tar -C ~/xfer -cf - f61hxi18' | ssh lem 'tar -C <D>/start -xf -'`;
   - compare `sha256sum` of every file on both ends, then delete `~/xfer/f61hxi18`.
3. Record in R0 the copies (sizes, hashes) and LEM's quota (`lfs quota -h -p 649 /lustre/pd03`).

### S1. Build, on branch `ctx_extend`

| # | What | Where |
|---|---|---|
| B1 | **AME's start options**, typed, in `CheckpointLoadSchema`: `rebuild_slopes: bool = False`, `far_tau_scale: float = 1.0`, `far_tau_min_horizon: Optional[float] = None`. Applied right after a weights-only load, and never on a continuation. `rebuild_slopes` sets every `AMEAttention`'s `slopes` back to the layer's own ladder for this run's `sequence_length`. `far_tau_scale` multiplies τ on the heads whose horizon in that ladder is at least `far_tau_min_horizon`. Both raise on a model without AME layers, or with `slopes` or `learnable_slopes` set. The code logs every layer's new horizons and τ. One helper in `src/core/ame.py` serves the trainer and the eval scripts. It must work under FSDP2 (τ is a sharded parameter there). Scores stay a function of token ids and distance | `src/definitions.py`, `main.py`, `src/core/ame.py` |
| B2 | **Dense RoPE scaling:** `rope_scaling` beside `rope_base` (`model.encoder.block_fn.attention_fn.rope_scaling`), through `build_attention` and `RoPEAttention` to `RoPE`. Types: `linear` (`factor`) and `llama3` (`factor`, `original_max_position_embeddings`, `low_freq_factor`, `high_freq_factor`); null is today's. `rope_scale_freqs: true` keeps its meaning (`llama3` with 32, 8192, 1, 4); setting both is an error. ABF needs no code: `rope_base` | `src/core/attention.py`, `src/core/model.py` |
| B3 | **The long-document builder** and its CPU job ([Data](#data-the-long-rows)) | `scripts/build_long_docs.py` |
| B4 | **`long_rows` and `split_rows`** in `FineWebEduDataset` ([Data](#data-the-long-rows)) | `src/core/datasets.py` |
| B5 | **`scripts/eval_context.py`:** given an export, the context T, the AME transform (`--slopes trained\|rebuilt`, `--tau-scale`, `--tau-min-horizon`) or dense's RoPE setting (`--rope-scaling`, `--rope-base`), it builds the model at T (the export's config with `common.sequence_length` and the attention's `seq_len` set to T+1), loads the weights strictly, and gives every [measure](#the-long-document-eval-set) with `numerics` `as_trained`. It writes `<D>/eval/<W&B id>/<tag>.json`, plus `<tag>.npz` with the per-window losses for the bootstrap. `--holdout2k` scores the standard 2k held-out set | `scripts/` |
| B6 | **`scripts/eval_probes.py`:** P1, P2a, P2b and P3 for an export and a setting as in B5; the same output layout | `scripts/` |
| B7 | **`scripts/context_tables.py`:** reads `<D>/eval` and prints the R tables, with the paired bootstrap CIs | `scripts/` |
| B8 | **Configs** in `configs/ctx_extend/`: one per (start model, stage), each composed from the LEM config of the start model's recipe plus the [recipe](#the-recipe); the LR and RoPE grids as `^` keys. The bases: AME `mha` `configs/standard/ame_h12.yaml` (`f61hxi18`'s recipe; `_4gpu` at h16); `gqka` and `gqa` `configs/ame_kv/ame_<layout>_h12.yaml` and `…_h16_4gpu.yaml`; dense h12 `configs/ame_gate/dense_h12_Aelem_sig_lr7.yaml` (`mn4us9qy`'s); dense h16 S5a's config. Also S5a's pretraining configs. Also `scripts/paired_gap.py` from branch `bank_sigma_grid`, for paired train-loss gaps between runs of a stage | `configs/ctx_extend/` |

**Tests (CPU),** in `tests/`, each named after its item:

- **B1:** after a weights-only load of a 2k AME checkpoint into an 8k model, every layer's `slopes` equals `horizon_ladder(…, 8193, …)`; without the option they equal the checkpoint's. Exactly the heads whose new horizon is at least the threshold get τ × f. A continuation applies neither. Under FSDP2 (the existing 2-process CPU harness), the full τ equals the 1-process result.
- **B2:** `rope_scaling: null` gives today's tables bit for bit, and `llama3` (32, 8192, 1, 4) gives `rope_scale_freqs: true`'s. `linear` with factor s gives at position s·p the unscaled table's values at p. An 8k dense model loads a 2k checkpoint strictly.
- **B4:** the five [invariants](#data-the-long-rows).
- **B5:** on a 2k export, `--holdout2k` with `--slopes trained` equals `eval_holdout.py`'s `holdout_ce` to 1e-6. The far-copy and near-copy masks are right on a hand-made sequence.
- **B6:** samples are identical for one seed, and every cue is unique in its context.

**Gate:** `black --check` clean and the CPU tests green on `ctx_extend`, with the pytest summary line quoted in R1.

**Smoke on LEM** (about 2 GPU-h). Each run is a config of B8 with `n_steps` set:

| Smoke | Run | Checks |
|---|---|---|
| K1 | `ext8k_ame_gqa_h12`, 30 steps, 1 GPU | the load is strict; the run starts at step 0 with a W&B run of its own; the log shows the rebuilt horizons and the scaled τ; step 1's train loss is within 0.3 of `0tr5d8zk`'s last (a broken load gives about 10); no NaN; s/step; peak memory |
| K2 | `ext8k_dense_abf_h12`, 30 steps | the same for dense, against `mn4us9qy`'s last train loss; the gate's weights load |
| K3 | `ext8k_ame_mha_h12`, 10 steps | the torch.save checkpoint with a v1 bank sidecar loads |
| K4 | `ext8k_ame_gqa_h16`, 20 steps, 4 GPUs | FSDP2 and memory-parallel banks load and train; τ is scaled on the sharded parameter |
| K5 | `eval_context.py --holdout2k` on `0tr5d8zk`'s export | equals its logged `final_ce` within 0.001 (`final_ce_as_logged`) |

The measured s/step replace the estimates in [Budget](#budget).

### S2. Zero-shot at 8k (no training)

- `eval_context.py` and `eval_probes.py` at 8k on the four h12 start exports:
  - each of the three AME models with five settings: slopes as trained; rebuilt; rebuilt with τ × 1.25, × 1.5 and × 2 on the heads whose new horizon is at least 2,048 (heads 7–11);
  - dense with four: plain RoPE, PI ×4, NTK-by-parts ×4, base 500,000.
- One or a few 1-GPU jobs on LEM, about 2 GPU-h: plain `sbatch` scripts run in a LEM clone of `ctx_extend`, with the environment activated as `configs/_cluster/lem.yaml` does it.
- **Decide the AME start setting** by [table 1](#1-the-ame-start-setting-s2); it starts every 8k AME run.
- Dense's method is not picked here: methods that do poorly without training, such as PI, do well after it.
  - PI was made to be fine-tuned: 1,000 steps at LR 2e-5 took LLaMA 7B from 2k to 32k, and its passkey reach covered the 32,768 tokens after 200 steps ([arXiv 2306.15595](https://arxiv.org/abs/2306.15595)).
  - In continued pretraining, the larger base (ABF, 10,000 → 500,000) did slightly better than PI and was the only variant that kept first-sentence retrieval up to 32,768 tokens ([arXiv 2309.16039](https://arxiv.org/abs/2309.16039)).
- These are also the "before" numbers of the h12 models (R2).

### S3. The h12 extensions

| # | Run | Start | LR | AME start / dense RoPE | Est. GPU-h |
|---|---|---|---|---|---:|
| A1 | `ext8k_ame_mha_h12_lr10` | `f61hxi18` (copied in S0) | 10 | S2's setting | 2.0 |
| A2 | `ext8k_ame_gqka_h12_lr10` | `oqir5gzy` | 10 | S2's setting | 2.0 |
| A3 | `ext8k_ame_gqa_h12_lr10` | `0tr5d8zk` | 10 | S2's setting | 2.0 |
| A4 | `ext8k_ame_gqa_h12_lr9` | `0tr5d8zk` | 9 | S2's setting | 2.0 |
| A5 | `ext8k_ame_gqa_h12_lr11` | `0tr5d8zk` | 11 | S2's setting | 2.0 |
| D1 | `ext8k_dense_pi_h12_lr9` | `mn4us9qy` | 9 | PI ×4 | 1.75 |
| D2 | `ext8k_dense_ntk_h12_lr9` | `mn4us9qy` | 9 | NTK-by-parts ×4 | 1.75 |
| D3 | `ext8k_dense_abf_h12_lr9` | `mn4us9qy` | 9 | base 500,000 | 1.75 |
| D4, D5 | `ext8k_dense_<method>_h12_lr8`, `…_lr10` | `mn4us9qy` | 8, 10 | the method of [table 2](#2-denses-rope-method-s3) | 3.5 |

- A1–A5 and D1–D3 go in together; D4 and D5 follow once D1–D3 are scored.
- **Edges:** if `gqa`'s best LR is 9 or 11, it runs once more at 8 or 12; the same for dense at 7 or 11.
- **Reruns:** if `gqa`'s best LR is not 10, `mha` and `gqka` run again at it (A6, A7).
- **Every finished run is scored:** `eval_context.py` at 8k as the run left the model (its slopes and τ are in the export), `--holdout2k`, and `eval_probes.py`. Downstream `fast` is in the job.
- Records: R3 (the runs) and R4 (the results).

### S4. The layout, and the h12 controls

1. **Decide the layout** by [table 3](#3-the-ame-layout-s4), and write the decision with its numbers in the Decisions log.
2. **Controls:** `ctl2k_ame_<layout>_h12_lr<best>` from the chosen layout's start model and `ctl2k_dense_h12_lr<best>` from `mn4us9qy`, each at its family's best LR (about 1.5 and 1.3 GPU-h).
3. **Score the controls** at 2k (`--holdout2k`) and at 8k, zero-shot, with the start setting their extensions used.
4. **Write the h12 verdict** by [table 4](#4-ame-against-dense-s4-at-h12-s5-at-h16), and decide on S7 by [its trigger](#5-the-triggers).

### S5. h16

a. **The pair on one cluster:** pretrain dense v6 at h16 on LEM as `std_dense_h16_lr7_v6_4gpu`, the recipe of `doma3i9b` (about 15 GPU-h). Its config: `configs/standard/dense_h16_4gpu.yaml` if recipe v6 is committed on `ame_main` by then (merge `ame_main` into `ctx_extend` to get it); otherwise `configs/ctx_extend/std_dense_h16_lr7_v6_4gpu.yaml`, which is `configs/ame_gate/dense_h16_Aelem_sig_4gpu.yaml` (LEM, 4 GPUs) with `trainer.learning_rate: 7` and the v6 name and tags. Either composes to `doma3i9b`'s model, data and training but for the cluster: check that with a test before submitting. If the layout is `mha`, also `std_ame_h16_lr8_v5_4gpu` (`configs/standard/ame_h16_4gpu.yaml`; about 19 GPU-h) and `std_ame_h12_lr8_v5` (`configs/standard/ame_h12.yaml`; about 5 GPU-h), and S3's `mha` run is repeated from the LEM h12 model at the best LR. Each new model is compared with its entropy twin by `final_ce`: expect them within about 0.02.

b. **Zero-shot at 8k** of the h16 start models: the chosen AME layout with S2's five settings, dense with its method. If another AME setting is better at h16 by [table 1](#1-the-ame-start-setting-s2), the h16 runs use it.

c. **Extensions,** from LEM-trained start models only (`8qox0xs1` or `v9310pxn`, or S5a's models): the chosen AME layout at h12's best LR and one step lower; dense likewise (four runs, about 4.3 and 3.6 GPU-h each). The edge rule applies. If the layout came from row 3 of table 3, `gqka` and `gqa` both run at the best LR (one more run).

d. **Controls:** `ctl2k_` for both families at their best h16 LR (about 3.4 and 2.9 GPU-h).

e. **Score** as in S3, and **write the h16 verdict** (table 4). It answers Q1, Q3 and Q4; h12 supports it.

### S6. 32k (only if its trigger holds)

- **Trigger:** see [table 5](#5-the-triggers). If it fails, record which condition failed and skip to S8.
- **Data:** `scripts/build_long_docs.py` for T = 32,769.
- **Zero-shot screen at 32k,** from the S5 8k models at their best LR:
  - AME: slopes rebuilt for 32k, τ × 1, 1.25 and 1.5 on the heads whose new horizon is at least 8,192;
  - dense: its method set for 32k.
  - Pick the AME setting by table 1.
- **Runs:** `ext32k_ame_<layout>_h16_lr<n>` and `ext32k_dense_<method>_h16_lr<n>`, at their 8k best LR (about 7 and 5.5 GPU-h).
- **Score** at 32k: the gain over 2k and over 8k, far copies before x₂₄₅₇₆, loss by position, and the probes up to d = 30,720.

### S7. From scratch (only if its trigger holds)

- **Trigger:** see [table 5](#5-the-triggers). If it fails, record it and skip.
- **Runs, at h12:**

| # | Run | What | Est. GPU-h |
|---|---|---|---:|
| F1 | `pre_ame_<layout>_h12_hf16_lr8` | AME pretrained at 2k, 4B tokens, with `common.attention.ame.horizon_factor: 16`: its ladder is then already the 8k ladder (16 … 32,784 tokens) | 5 |
| F2 | `ext8k_ame_<layout>_h12_hf16_lr<best>` | F1 extended as in S3, with `rebuild_slopes: false` and `far_tau_scale: 1`: its slopes and τ were trained for 8k already | 2 |
| F3 | `pre8k_ame_<layout>_h12_lr8` | AME pretrained at 8k from step 0: 4B tokens, 3,815 steps of 128 × 8,193, with the long-row mix throughout (it needs about 325,000 train windows; build them) | 7 |
| F4 | `pre8k_dense_h12_lr7` | the same for dense, with plain RoPE (base 10,000) | 6 |

- **Read them:**
  - if F3's gain from context reaches at least 0.8 of F4's, AME's attention can use 8k at this size, and the problem is the extension, which F2 tests;
  - if not, AME's attention is the limit at this size.
- Write the conclusion into Q1.

### S8. The report

1. Fill the [Summary](#summary) and the Decisions log.
2. In [ame_inference_plan.md](ame_inference_plan.md), keep P2's pointer to this doc current.
3. Set the status line to complete.
4. Update the memory note `project_ame_context_extension.md`.
5. Commit the doc on `ame_main` (only its own hunks) and on `ctx_extend`. Push nothing. Merge nothing.

## Decision tables

### 1. The AME start setting (S2)

| Step | Rule |
|---|---|
| 1 | The lowest loss at 8k, averaged over the three h12 AME models (each model's windows weighted equally) |
| 2 | If another setting's difference to it has a CI that includes 0, the one of the two with the larger far-copy gain |
| 3 | Still level: the smaller τ factor |

At h16 (S5b) and 32k (S6) the same rule, over the models of that stage.

### 2. Dense's RoPE method (S3)

| Step | Rule |
|---|---|
| 1 | Of D1–D3, the lowest loss at 8k |
| 2 | Level (by [the rule](#when-a-difference-counts)): the larger gain from context |
| 3 | Still level: ABF, the one with a single number to set |

### 3. The AME layout (S4)

The first row that holds decides.

| What the h12 runs show at 8k | Decision |
|---|---|
| 1. No layout gains from the longer context: every layout's gain has a CI that includes 0, or is below 0.01 nats | not a question of layout. Run S7 before any h16 AME run |
| 2. `gqka` and `gqa` both fall further behind `mha`: in loss at 8k by 0.022 more than at 2k, or in gain by more than the LR band | sharing values hurts at length. Then `mha`, whose cache is as large as dense's. The other option is a grouped model whose far heads share their values with near heads, the `slopes` option in another order. That needs a new 2k pretraining, because a trained head cannot take over another's slope, so ask Maciej before choosing it |
| 3. `gqka` is better than `gqa`, in loss at 8k or in gain | `gqka`, once h16 shows the same (S5c runs both) |
| 4. Otherwise | `gqa` |

### 4. AME against dense (S4 at h12, S5 at h16)

| Measure | Reading |
|---|---|
| R = AME's gain from context / dense's, both extended, with its CI | R ≥ 0.8: AME uses the long context about as well as dense. 0.5 ≤ R < 0.8: it uses less of it. R < 0.5: little of it |
| The same ratio for far copies | how much of that is copying |
| The loss gap AME − dense at 8k, minus the same gap at 2k (both extended) | if it counts and is positive, AME falls further behind with context |
| The 2k loss and downstream `fast` of each extended model, against its start model and its control | the cost at short range, and how much of it the longer rows cause |
| P1, P2a, P2b, P3: the largest distance each model passes | what each attention can and cannot retrieve |

### 5. The triggers

| Stage | Runs when | Otherwise |
|---|---|---|
| S6, 32k | (a) at h16, both families' extended models gain from context (CI excludes 0); (b) the builder finds at least 22,400 train windows of 32,769 tokens in one CPU job of at most 24 h; (c) there are at least 100 held-out documents of 32,769 tokens or more | skipped, with the reason recorded. If only (c) fails, ask Maciej whether to add an outside set of long documents for the 32k eval (PG-19's test split is the usual one) |
| S7, from scratch | at h12, row 1 of table 3 holds, or the chosen AME layout's R is below 0.5 | skipped, with the reason recorded |

## Budget

LEM GPU-hours, estimated from the 2k step times on LEM:

- **AME:** h12 4.4 s/step on 1 GPU; h16 2.0 s/step on 4 GPUs.
- **Dense:** h12 3.8 s/step; h16 1.6 s/step.
- **Longer rows:** FLOPs per token grow by ×1.35 (h12) and ×1.30 (h16) at 8k, and by ×2.7 and ×2.5 at 32k. The estimates take ×1.5 at 8k as a margin.
- **Overhead:** about 0.3 h per run for the start, the final eval, the export and downstream.

**Measured at 8k (S1, K1–K4):** AME h12 5.5 s/step on 1 GPU (`gqa` 5.48, `mha` 5.55); dense h12 4.9; AME h16 2.53 on 4 GPUs. That is 0.83–0.86 of the estimates above (×1.5 included), so dense h16 at 8k should take about 2.0 s/step. A 954-step run then costs about 1.65 GPU-h (AME h12), 1.5 (dense h12) and 3.3 (AME h16), with the start, the 8k eval, the export and downstream `fast` (about 10 min).

| Stage | Runs | GPU-h |
|---|---|---:|
| S1 | smoke K1–K5 | 2 |
| S2 | 19 zero-shot settings and probes | 2 |
| S3 | 10 runs, plus up to 4 edge or rerun runs | 19 (+8) |
| S4 | 2 controls, scoring | 4 |
| S5 | dense h16 pretraining on LEM (15), 4–5 extensions, 2 controls, scoring | 40 (+4); +24 if `mha` |
| S6 | 2 runs and the screen, if triggered | 14 |
| S7 | 4 runs, if triggered | 20 |
| **Total** | | **67 without the conditional runs; at most about 140** |

**Used, 2026-12-19 12:50:** 77.4 GPU-h. That is `sacct`'s elapsed time × GPUs over this plan's LEM jobs since 00:00, with the running S7 runs counted so far; three `gdn2_bench_*` jobs of another session are left out. By item: S5a 14.5; the h12 extensions 22.9 and the h16 extensions 17.2, the smoke runs and the running edge run included; S2 4.9; S5b 4.2, the start models' downstream included; the controls 2.3; S7 so far 5.0; scoring about 5; the three builds 1.2. Still to come: S7 about 13 more, S5c's last edge run about 3, S5d about 6.5, scoring about 3. That is about 103 in all without S6.

Ask Maciej before the total passes **160 GPU-h**. CPU jobs (the builder, conversions) run on `plgrid-lem-cpu`.

## Rules for the agent

**Where things go**

- **This doc is the record.** After each stage, fill its R tables and commit the doc. Commit on `ame_main` in `/home/maciej/code/nano`, staging only this doc's hunks, and on `ctx_extend`. Other sessions keep uncommitted changes in the main checkout; on 12-19: the dense v6 configs in `configs/standard/` and `tests/test_ame_gates.py`, `tests/test_ame_gqa.py`, `tests/test_dense_gates.py`, `documents/notes/ame_async.md`, `scripts/free_gpus.sh`, `documents/presentations/` and `documents/scripts/ame_async.ipynb`. Never stage them: `git add` this doc by its path, and check `git diff --cached --stat` before committing.
- **Code only on `ctx_extend`,** in `/home/maciej/code/nano-ctx-extend`, reached by absolute path and `git -C`. Never change the session's working directory, never switch the main checkout's branch.
- **Never push, never merge into `ame_main`, never delete a branch.** Merging is Maciej's decision at the end.

**Submitting and secrets**

- **Submit from the worktree,** with everything committed (`run_exp.py` pushes untracked files too), using `run_exp.py`'s steps in two halves (documents/concepts/evaluation.md, "Submitting without leaving your W&B key on the cluster"). The W&B key stays in the environment and reaches LEM on stdin only: never in an argument list, a file, a commit or memory.
- **LEM:**
  - every job excludes node r16-11;
  - nothing over 1 GB runs on the login node;
  - batch ssh commands into few sessions; a hung `ssh lem` is fixed with `ssh -O exit lem`;
  - check the file and space quota before large writes;
  - steps 4–7× slower with the GPU idle between steps is Lustre, not the code: record it and let the run go on.
- **Entropy** is only for S0's copy, from `mstefaniak`, one ssh session at a time.

**Watching runs**

- Know each run's expected s/step and range of loss before it starts.
- Check about 2 minutes after a run starts (job state, the first steps, the first W&B row), then wake at the runs' expected end. No checks in between unless a job dies or a loss is NaN.
- End every turn with `⏳ WAITING — <what runs> · wake trigger: <…>` or `✅ DONE — <…>`.

**Deciding and asking**

- **Decide by the tables above,** pick the recommended option, write one line on why in the Decisions log, and go on.
- **Ask Maciej only for:**
  - a change of scope, target or success criteria;
  - the second option of table 3, row 2;
  - more than 160 GPU-h;
  - cancelling a job (first name its job id and config);
  - anything outward-facing.
- Never message other sessions.

**Numbers and records**

- A number in this doc carries its W&B id, job id or export path.
- A run that failed or was cancelled is listed in R3 as "ignore", with the reason.
- `final_ce` is rounded through bf16 (±0.008); the eval scripts' float64 numbers decide.
- Never write to a W&B run that is still going.

## What can mislead

- **One pretraining run per layout.** Which heads learn to copy is partly luck: `gqka` starts from `mha`'s banks, yet only one of the nine copy heads each of them ends with is the same. A `gqka` win has to repeat at h16.
- **`f61hxi18` is a favourable reference.** It is the best of nine gate variants and was trained on entropy, whose FineWeb is another copy. That can widen the loss gaps to the grouped models, but much less the gains.
- **Far heads share in the grouped models.** With 8k slopes, the five far heads of a grouped h12 model read three value heads. In the 26-model study above, halving the key-value heads did not hurt a dense model, but four query heads per key-value head together with sliding windows cost 9 points on a long-context benchmark (HELMET). AME's slopes act somewhat like a soft window (an analogy, not a measurement).
- **The QK-norm** was the most harmful choice in that study. All our models use it, so it cannot decide anything here, but it may hold all of them back. Raising τ is the counter-measure for AME; dense learns its τ.
- **Dense's method is chosen at h12 and one LR,** then kept at h16 and 32k.
- **A lower loss at 8k does not show that far context is used.** AME's distance term is ALiBi's linear penalty, with its own ladder of slopes, and ALiBi's long contexts act as a window: under sliding-window evaluation it "cannot improve perplexity" beyond its training length (Press et al., [arXiv 2108.12409](https://arxiv.org/abs/2108.12409), App. B.2), and for distant tokens it is "highly similar to windowed attention" (Chi et al., [arXiv 2212.10356](https://arxiv.org/abs/2212.10356)). Hence the gain from context and the far copies, which compare a model with itself on a 2k window.
- **The 8k `final_ce`** is measured on packed rows, mostly short documents. The long-document set decides, not it.
- **The eval documents** are FineWeb-Edu's long documents only. Books or code may behave otherwise.
- **The extension changes the data too:** more long documents. The controls separate that from the longer rows.
- **Models this small** score low on any long-context task. Read the probes relative to each other, not against published numbers for 7B models.

## Records

### R0. Inventory

| Item | Value | Source, date |
|---|---|---|
| Start checkpoints and exports on LEM | the five LEM rows of [Starting models](#starting-models): all present, each export with `config.yaml`, `meta.json`, `model.safetensors` | listed on LEM, 2026-12-19 |
| LEM project 649 quota | 19.76T of 26.37T soft; 740,244 files of 1,887,232 soft | `lfs quota`, 2026-12-19 |
| `f61hxi18` copied to `<D>/start/f61hxi18` | `checkpoint/step_3814` (torch.save backbone 2,201,903,687 B, v1 sidecar `memory_parallel_rank0.pt` 11,126,470,095 B, training state 1,497 B) and `export/step_3814` (39 files, 4,449,537,373 B, with `downstream/`). sha256 equal on both ends for all 42 files. Streamed from h100a through this machine (`srun` jobs 54492 and 54493, 209 s and 873 s, about 21 MB/s) instead of staged in `~/xfer`: entropy's `/home` held 114.1 of its 120 GB. Nothing is left on entropy | `sha256sum` on h100a and on LEM, 2026-12-19 |
| Census at 8k | **Held out** (all 262,144 rows, 266.8M tokens): documents of ≥ 2,049 / 4,097 / 8,193 / 16,385 / 32,769 / 65,537 tokens are 8.9% / 2.8% / 0.87% / 0.19% / 0.030% / 0.0069% of the documents and 39.4% / 23.0% / 12.2% / 4.9% / 1.5% / 0.56% of the tokens: 23,285 / 7,415 / **2,280** / 491 / **79** / 18 documents. 4.62 characters per token. **Eval windows: 2,280** (`long_eval_8193.u16`). **Train** (first round: 1,280,000 rows from the segments' middles, 1.31B tokens): ≥ 8,193 tokens are 0.90% of the documents (11,467) and 12.7% of the tokens; ≥ 32,769: 0.035% (446), 1.7%. **Train windows: 92,899** (`long_train_8193.u16`, 1.52 GB) from 160,000 rows of each of the 64 segments (10.24M rows, 8 rounds), against 89,549 sought (110% of the 81,408 needed); one document of ≥ 8,193 tokens in the first round failed the character filter (< 2 characters per token). For S6: 79 held-out documents of ≥ 32,769 tokens, fewer than table 5's 100 | `<D>/data/long_{eval,train}_8193.json`; LEM job 6637873 (1 H100 node's 16 CPUs, 23 min; code 8754ece96a), 2026-12-19 |
| Census at 32k (S6) | **Held out:** the same census as at 8k; **79** documents of ≥ 32,769 tokens (0.030% of the documents, 1.5% of the tokens), so **79 eval windows** (`long_eval_32769.u16`), fewer than table 5's 100: condition (c) fails. **Train:** **22,730 windows** of 32,769 tokens (`long_train_32769.u16`, 1.49 GB) against the 22,388 sought (110% of 954 × 32 × 2/3 = 20,352), from 1,040,000 rows of each of the 64 segments (66.56M rows, 52 rounds) in 1,120 s: condition (b) holds. The first round's census equals 8k's (the same rows): ≥ 32,769 tokens are 0.035% of the documents (446) and 1.7% of the tokens. No document of ≥ 32,769 tokens failed the character filter (≥ 65,538 characters) | `<D>/data/long_{eval,train}_32769.json`; LEM job 6639953 (an H100 node's 16 CPUs, 19 min; code `<D>/code/a3eaef11`, which the files record as `unknown`: `CODE_COMMIT` was not passed to the job), 2026-12-19 |

### R1. Build

| Item | Commit | Result |
|---|---|---|
| B1–B8 | `762b4a37` (B1, B2, B4), `8754ece9` (B3), `de9fdb9f` (B5–B7, and `load_export` takes a config and a `prepare` hook), `a3eaef11` (B8; `scripts/eval_settings.py`, which runs many settings in one job; `scripts/paired_gap.py`) | built as specified; tests in `tests/test_context_extension.py` and `tests/test_ame.py`. Code on LEM: `<D>/code/a3eaef11` (`git archive`, with a `CODE_COMMIT` file) |
| Tests and black | `a3eaef11` | `1320 passed, 92 deselected in 1958.68s (0:32:38)`: `pytest -m "not gpu and not slow and not network"` in the pixi env (torch 2.7.1, as pinned), with the test data linked into the worktree; `black==25.1.0 --check --extend-exclude='\.ipynb$' .` clean |
| K1–K5 | `a3eaef11` | all pass, K2 by the reading in the Decisions log. Table below |
| Measured s/step: AME h12, dense h12, AME h16 | `a3eaef11` | AME h12 5.48 (`gqa`), 5.55 (`mha`); dense h12 4.89; AME h16 2.53 (`gqa`, 4 GPUs). Median of the smoke runs' steps 2 on; 1 H100 at h12, one node of 4 at h16 |

| Smoke | Job, W&B | Checks |
|---|---|---|
| K1 `ext8k_ame_gqa_h12`, 30 steps, τ × 1.5 | 6637967, `2fdfa5g2` | strict load; step 0 and a W&B run of its own; the log lists every layer's rebuilt horizons and τ, with τ × 1.5 on heads 7–11 only; step 1's loss 3.2031, 0.116 above `0tr5d8zk`'s 3.0875; no NaN; 5.48 s/step; peak 67.0 GiB; `final_ce` at 8k 3.1650 after 30 steps; checkpoint, export and downstream `fast` at the end |
| K2 `ext8k_dense_abf_h12`, 30 steps | 6637970, `chd9e5a9` | strict load, gate weights included; step 1's loss 3.4375, **0.447** above `mn4us9qy`'s 2.9906 (the plan's line is 0.3), 3.11 at step 15, 3.0625 at step 30; no NaN; 4.89 s/step; peak 52.6 GiB; `final_ce` at 8k 3.0928; checkpoint, export and downstream at the end |
| K3 `ext8k_ame_mha_h12`, 10 steps | 6637972, `mk7ek5mn` | the torch.save checkpoint and its v1 sidecar `memory_parallel_rank0.pt` load; step 1's loss 3.1875, 0.115 above `f61hxi18`'s 3.0727; 5.55 s/step; peak 72.6 GiB; checkpoint 12.9 s, export 5.1 s |
| K4 `ext8k_ame_gqa_h16`, 20 steps, 4 GPUs, τ × 1.5 | 6637973, `iyfblxor` | FSDP2 with the banks split 4 ways (`mem_parallel_size=4`, 0.309B bank parameters per rank) loads; `extend_context` runs on every rank and the four ranks report the same full τ, × 1.5 on heads 10–15 only; step 1's loss 2.9531, 0.138 above `8qox0xs1`'s 2.8148; no NaN; 2.53 s/step; peak 43.4 GiB per GPU; `final_ce` at 8k 2.9014 after 20 steps; checkpoint 5.5 s, export at the end; 7 min in all |
| K5 `eval_context.py --holdout2k`, `0tr5d8zk`'s export at 2,049 | 6637957 | `final_ce_as_logged` 3.12988 against the logged 3.12891: 0.00098, inside 0.001. That is one bf16 step (1/64) in one of the 16 batches of 512 rows, divided by 16. The exact `holdout_ce` is 3.13134; the per-row means average to it within 1e-7. 7 min (414 s for the two passes over the 2k set) |

### R2. Zero-shot at 8k (S2, S5b, S6)

S2, 2026-12-19: jobs 6637990 (`f61hxi18`), 6637981 (`oqir5gzy`), 6637982 (`0tr5d8zk`), 6637983 (`mn4us9qy`), code `a3eaef11`; files `<D>/eval/<W&B id>/<setting>.{json,npz,probes.json,probes.npz}`; table by `scripts/context_tables.py rows`. Loss at 8k: the last 1,024 targets of the 2,280 held-out windows, with a 95% bootstrap CI over windows. Gain: the same targets with only the last 2,048 tokens as context, minus with all 8,192. Loss by position: input positions 0–256 / 256–1k / 1k–2k / 2k–4k / 4k–8k. Loss at 2k: `holdout_ce` on the 2k set with the setting applied. P1–P3: the largest distance (P1, P2a, P2b) or context (P3) passed, accuracy ≥ 0.5 over 100 samples (P3: 20 per depth). Downstream: the start export's own `fast` scores (`oqir5gzy` and `0tr5d8zk` have none: trained before 12-16).

With the setting as trained (slopes trained, plain RoPE), each model's 2k score reproduces its logged `final_ce` through `final_ce_as_logged`: `f61hxi18` 3.12109 (logged 3.12109), `oqir5gzy` 3.14648 (3.14648), `mn4us9qy` 3.02832 (3.02832); `0tr5d8zk` 3.12988 against 3.12891, one bf16 step in one batch (as K5). `f61hxi18` was trained on entropy: its 2k set, read from LEM's FineWeb copy, reproduces entropy's number, so the held-out rows are the same.

| Run | Setting | Loss at 8k | Gain from context | Far copies | Near copies | Loss by position | Loss at 2k | Downstream fast (mean; LAMBADA) | P1 | P2a | P2b | P3 |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| 0tr5d8zk | L8193.slopes-rebuilt | 3.2110 [+3.1874, +3.2346] | +0.0163 [+0.0154, +0.0171] | +0.1531 [+0.1480, +0.1583] | -0.0096 | 3.161 / 3.123 / 3.202 / 3.228 / 3.223 | 3.1517 |  | 1024 | 1024 | 256 | none |
| 0tr5d8zk | L8193.slopes-rebuilt.tau1.25-h2048 | 3.2182 [+3.1945, +3.2416] | +0.0187 [+0.0176, +0.0198] | +0.2056 [+0.1989, +0.2127] | -0.0050 | 3.168 / 3.131 / 3.211 / 3.238 / 3.232 | 3.1568 |  | 1024 | 2048 | 256 | none |
| 0tr5d8zk | L8193.slopes-rebuilt.tau1.5-h2048 | 3.2399 [+3.2163, +3.2633] | +0.0164 [+0.0152, +0.0177] | +0.2311 [+0.2236, +0.2389] | -0.0024 | 3.180 / 3.147 / 3.230 / 3.259 / 3.254 | 3.1704 |  | 1024 | 4096 | 256 | none |
| 0tr5d8zk | L8193.slopes-rebuilt.tau2-h2048 | 3.2925 [+3.2696, +3.3155] | +0.0094 [+0.0081, +0.0107] | +0.2477 [+0.2395, +0.2560] | -0.0020 | 3.206 / 3.185 / 3.275 / 3.310 / 3.307 | 3.2054 |  | 1024 | 4096 | 256 | none |
| 0tr5d8zk | L8193.slopes-trained | 3.2145 [+3.1904, +3.2385] | +0.0049 [+0.0046, +0.0051] | +0.0320 [+0.0305, +0.0335] | 0.0015 | 3.152 / 3.112 / 3.194 / 3.225 / 3.225 | 3.1313 |  | 256 | 256 | 256 | none |
| f61hxi18 | L8193.slopes-rebuilt | 3.2023 [+3.1781, +3.2260] | +0.0119 [+0.0111, +0.0126] | +0.1190 [+0.1148, +0.1234] | -0.0057 | 3.143 / 3.109 / 3.187 / 3.215 / 3.213 | 3.1387 | 0.5605; 0.1467 | 1024 | 1024 | 256 | none |
| f61hxi18 | L8193.slopes-rebuilt.tau1.25-h2048 | 3.2084 [+3.1840, +3.2318] | +0.0142 [+0.0133, +0.0151] | +0.1649 [+0.1593, +0.1706] | -0.0026 | 3.149 / 3.116 / 3.195 / 3.224 / 3.220 | 3.1437 | 0.5605; 0.1467 | 1024 | 1024 | 256 | none |
| f61hxi18 | L8193.slopes-rebuilt.tau1.5-h2048 | 3.2258 [+3.2013, +3.2493] | +0.0130 [+0.0120, +0.0141] | +0.1963 [+0.1898, +0.2032] | -0.0011 | 3.158 / 3.130 / 3.211 / 3.242 / 3.238 | 3.1553 | 0.5605; 0.1467 | 1024 | 2048 | 256 | none |
| f61hxi18 | L8193.slopes-rebuilt.tau2-h2048 | 3.2678 [+3.2434, +3.2912] | +0.0082 [+0.0070, +0.0094] | +0.2268 [+0.2191, +0.2346] | -0.0012 | 3.179 / 3.161 / 3.248 / 3.283 / 3.281 | 3.1852 | 0.5605; 0.1467 | 1024 | 4096 | 256 | none |
| f61hxi18 | L8193.slopes-trained | 3.2054 [+3.1809, +3.2295] | +0.0027 [+0.0025, +0.0028] | +0.0161 [+0.0152, +0.0170] | 0.0019 | 3.134 / 3.099 / 3.181 / 3.215 / 3.216 | 3.1192 | 0.5605; 0.1467 | 256 | 256 | none | none |
| mn4us9qy | L8193.base500000 | 3.9548 [+3.9363, +3.9744] | -0.2773 [-0.2822, -0.2722] | +0.1647 [+0.1526, +0.1771] | -0.2793 | 3.299 / 3.451 / 3.678 / 3.818 / 3.930 | 3.5428 | 0.5780; 0.2420 | none | 256 | none | none |
| mn4us9qy | L8193.rope-asis | 3.3527 [+3.3337, +3.3725] | -0.2702 [-0.2760, -0.2646] | -0.1508 [-0.1555, -0.1460] | -0.2969 | 3.094 / 3.011 / 3.067 / 3.165 / 3.289 | 3.0287 | 0.5780; 0.2420 | none | none | none | none |
| mn4us9qy | L8193.rope-linearx4 | 3.8856 [+3.8654, +3.9062] | -0.0142 [-0.0168, -0.0115] | +0.3783 [+0.3655, +0.3911] | -0.0443 | 3.695 / 3.785 / 3.890 / 3.920 / 3.910 | 3.7968 | 0.5780; 0.2420 | 256 | 4096 | none | none |
| mn4us9qy | L8193.rope-llama3x4 | 3.2478 [+3.2264, +3.2690] | -0.0567 [-0.0592, -0.0540] | +0.2743 [+0.2623, +0.2861] | -0.0951 | 3.100 / 3.062 / 3.171 / 3.233 / 3.258 | 3.0848 | 0.5780; 0.2420 | 4096 | 4096 | none | none |
| oqir5gzy | L8193.slopes-rebuilt | 3.2329 [+3.2090, +3.2564] | +0.0136 [+0.0128, +0.0144] | +0.1293 [+0.1241, +0.1346] | -0.0020 | 3.175 / 3.142 / 3.220 / 3.247 / 3.244 | 3.1693 |  | 1024 | 2048 | none | none |
| oqir5gzy | L8193.slopes-rebuilt.tau1.25-h2048 | 3.2398 [+3.2156, +3.2631] | +0.0149 [+0.0138, +0.0159] | +0.1762 [+0.1694, +0.1832] | 0.0031 | 3.181 / 3.148 / 3.227 / 3.256 / 3.251 | 3.1748 |  | 2048 | 4096 | 256 | none |
| oqir5gzy | L8193.slopes-rebuilt.tau1.5-h2048 | 3.2589 [+3.2350, +3.2824] | +0.0131 [+0.0119, +0.0143] | +0.2059 [+0.1981, +0.2139] | 0.0060 | 3.193 / 3.163 / 3.244 / 3.275 / 3.271 | 3.1879 |  | 2048 | 4096 | 256 | none |
| oqir5gzy | L8193.slopes-rebuilt.tau2-h2048 | 3.3066 [+3.2838, +3.3296] | +0.0090 [+0.0077, +0.0104] | +0.2327 [+0.2242, +0.2414] | 0.0076 | 3.222 / 3.202 / 3.286 / 3.320 / 3.319 | 3.2221 |  | 4096 | 7168 | none | none |
| oqir5gzy | L8193.slopes-trained | 3.2347 [+3.2102, +3.2588] | +0.0021 [+0.0020, +0.0023] | +0.0137 [+0.0128, +0.0147] | 0.0023 | 3.165 / 3.128 / 3.211 / 3.245 / 3.245 | 3.1471 |  | 256 | 1024 | 256 | none |

**S5b, 2026-12-19:** jobs 6638557 (`8qox0xs1`, `gqa`) and 6638558 (`v9310pxn`, `gqka`), from `<D>/jobs/s5b_ame_submit.sh`, S2's five settings each, 1 h 52 min each; 6639694 (`s6i0dv6j`, dense: plain RoPE and ABF), from `<D>/jobs/s5b_dense_submit.sh`, 19 min; all with `--holdout2k --probes`, code `a3eaef11`. The AME start models' downstream `fast` is from job 6639952 (`--no-wandb`, files in their exports). The 2k scores reproduce the logged `final_ce` to within 0.003: `8qox0xs1` 2.87305 (logged 2.87500), `v9310pxn` 2.85840 (2.85938), `s6i0dv6j` 2.78711 (2.79004). These models were trained and scored on 4 GPUs and are replayed on 1, which moves a few batch means by one bf16 step.

Table 1 at h16 (`context_tables.py settings`) picks **slopes rebuilt, τ as trained** for `gqa` alone, for `gqka` alone and for the two together, as at h12: every other setting's loss at 8k is higher with a CI that excludes 0. Both together: 2.9398 (rebuilt); trained +0.0022 [+0.0009, +0.0034]; τ × 1.25 +0.0081 [+0.0078, +0.0084]; × 1.5 +0.0298; × 2 +0.0876. `gqa` alone: rebuilt 2.9485, trained +0.0023 [+0.0010, +0.0036]; `gqka` alone: rebuilt 2.9311, trained +0.0021 [+0.0007, +0.0034]. Dense h16 loses from context zero-shot, as at h12: −0.256 as trained, −0.285 with ABF.

| Run | Setting | Loss at 8k | Gain from context | Far copies | Near copies | Loss by position | Loss at 2k | Downstream fast (mean; LAMBADA) | P1 | P2a | P2b | P3 |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| 8qox0xs1 | L8193.slopes-rebuilt | 2.9485 [+2.9242, +2.9719] | +0.0115 [+0.0108, +0.0122] | +0.0910 [+0.0868, +0.0954] | -0.0002 | 2.866 / 2.844 / 2.924 / 2.956 / 2.959 | 2.8914 | 0.6008; 0.1976 | 2048 | 2048 | 256 | none |
| 8qox0xs1 | L8193.slopes-rebuilt.tau1.25-h2048 | 2.9563 [+2.9319, +2.9799] | +0.0116 [+0.0109, +0.0124] | +0.1026 [+0.0980, +0.1072] | 0.0003 | 2.873 / 2.852 / 2.932 / 2.964 / 2.967 | 2.8965 | 0.6008; 0.1976 | 2048 | 2048 | 256 | none |
| 8qox0xs1 | L8193.slopes-rebuilt.tau1.5-h2048 | 2.9772 [+2.9527, +3.0009] | +0.0102 [+0.0094, +0.0110] | +0.1106 [+0.1057, +0.1155] | -0.0006 | 2.883 / 2.868 / 2.951 / 2.985 / 2.987 | 2.9098 | 0.6008; 0.1976 | 2048 | 2048 | 256 | none |
| 8qox0xs1 | L8193.slopes-rebuilt.tau2-h2048 | 3.0331 [+3.0085, +3.0566] | +0.0053 [+0.0044, +0.0062] | +0.1204 [+0.1153, +0.1257] | -0.0050 | 2.908 / 2.909 / 3.001 / 3.039 / 3.044 | 2.9462 | 0.6008; 0.1976 | 2048 | 2048 | 256 | none |
| 8qox0xs1 | L8193.slopes-trained | 2.9508 [+2.9257, +2.9746] | +0.0021 [+0.0019, +0.0023] | +0.0143 [+0.0132, +0.0154] | -0.0011 | 2.858 / 2.833 / 2.917 / 2.956 / 2.961 | 2.8717 | 0.6008; 0.1976 | 1024 | 1024 | 256 | none |
| v9310pxn | L8193.slopes-rebuilt | 2.9311 [+2.9065, +2.9545] | +0.0138 [+0.0130, +0.0146] | +0.1101 [+0.1051, +0.1150] | 0.0004 | 2.854 / 2.831 / 2.909 / 2.940 / 2.942 | 2.8803 | 0.6092; 0.2020 | 2048 | 2048 | 256 | none |
| v9310pxn | L8193.slopes-rebuilt.tau1.25-h2048 | 2.9394 [+2.9147, +2.9630] | +0.0156 [+0.0147, +0.0165] | +0.1403 [+0.1345, +0.1462] | 0.0012 | 2.860 / 2.839 / 2.919 / 2.951 / 2.951 | 2.8867 | 0.6092; 0.2020 | 2048 | 2048 | 256 | none |
| v9310pxn | L8193.slopes-rebuilt.tau1.5-h2048 | 2.9619 [+2.9371, +2.9854] | +0.0141 [+0.0131, +0.0151] | +0.1618 [+0.1554, +0.1683] | 0.0007 | 2.870 / 2.854 / 2.939 / 2.974 / 2.974 | 2.8999 | 0.6092; 0.2020 | 4096 | 4096 | 256 | none |
| v9310pxn | L8193.slopes-rebuilt.tau2-h2048 | 3.0218 [+2.9972, +3.0454] | +0.0040 [+0.0028, +0.0051] | +0.1793 [+0.1724, +0.1866] | -0.0043 | 2.892 / 2.890 / 2.988 / 3.033 / 3.035 | 2.9323 | 0.6092; 0.2020 | 4096 | 4096 | 256 | none |
| v9310pxn | L8193.slopes-trained | 2.9331 [+2.9079, +2.9570] | +0.0019 [+0.0018, +0.0021] | +0.0151 [+0.0140, +0.0162] | -0.0022 | 2.845 / 2.818 / 2.901 / 2.940 / 2.945 | 2.8590 | 0.6092; 0.2020 | 1024 | 1024 | 256 | none |
| s6i0dv6j | L8193.base500000 | 3.6768 [+3.6569, +3.6979] | -0.2846 [-0.2895, -0.2795] | +0.1947 [+0.1801, +0.2088] | -0.2339 | 3.000 / 3.150 / 3.387 / 3.544 / 3.660 | 3.2483 | 0.6415; 0.3268 | none | 7168 | none | 2048 |
| s6i0dv6j | L8193.rope-asis | 3.0816 [+3.0628, +3.1009] | -0.2556 [-0.2625, -0.2491] | -0.1824 [-0.1880, -0.1773] | -0.2101 | 2.816 / 2.743 / 2.800 / 2.907 / 3.023 | 2.7854 | 0.6415; 0.3268 | 256 | 256 | 256 | none |

### R3. Runs

| Stage | # | W&B name | W&B id | Job | Start model | LR | Setting | s/step | `final_ce` (own length) | State |
|---|---|---|---|---|---|---|---|---:|---:|---|
| S3 | D1 | `ext8k_dense_pi_h12_lr9` | `3a96l875` | 6638029 | `mn4us9qy` | 9 | PI ×4 | 4.92 | 2.9863 | done, scored (6638530) |
| S3 | D2 | `ext8k_dense_ntk_h12_lr9` | `oq24tgkb` | 6638031 | `mn4us9qy` | 9 | NTK-by-parts ×4 | 4.91 | 2.9854 | done, scored (6638531) |
| S3 | D3 | `ext8k_dense_abf_h12_lr9` | `mvfyqygr` | 6638034 | `mn4us9qy` | 9 | base 500,000 | 4.92 | 2.9854 | done, scored (6638532) |
| S3 | A1 | `ext8k_ame_mha_h12_lr10` | `bzjsi29o` | 6638414 | `f61hxi18` | 10 | rebuilt, τ as trained | 5.56 | 3.0986 | done (1 h 41 min), scored (6638859) |
| S3 | A2 | `ext8k_ame_gqka_h12_lr10` | `tb1eku9i` | 6638418 | `oqir5gzy` | 10 | rebuilt, τ as trained | 5.58 | 3.1270 | done (1 h 41 min), scored (6638860) |
| S3 | A3 | `ext8k_ame_gqa_h12_lr10` | `hd2n7bhn` | 6638419 | `0tr5d8zk` | 10 | rebuilt, τ as trained | 5.47 | 3.1113 | done (1 h 40 min), scored (6638861) |
| S3 | A4 | `ext8k_ame_gqa_h12_lr9` | `nm3m4zxv` | 6638423 | `0tr5d8zk` | 9 | rebuilt, τ as trained | 5.48 | 3.1250 | done (1 h 40 min), scored (6638862) |
| S3 | A5 | `ext8k_ame_gqa_h12_lr11` | `pgp0vb9e` | 6638424 | `0tr5d8zk` | 11 | rebuilt, τ as trained | 5.47 | 3.1064 | done (1 h 40 min), scored (6638863) |
| S3 | D4 | `ext8k_dense_abf_h12_lr8` | `l8wru5k9` | 6638553 | `mn4us9qy` | 8 | base 500,000 | 4.93 | 3.0010 | done (1 h 30 min), scored (6639092) |
| S3 | D5 | `ext8k_dense_abf_h12_lr10` | `q8riif50` | 6638554 | `mn4us9qy` | 10 | base 500,000 | 4.91 | 2.9795 | done (1 h 30 min), scored (6639093) |
| S3 | D6 (edge) | `ext8k_dense_abf_h12_lr7` | `got27tio` | 6639207 | `mn4us9qy` | 7 | base 500,000 | 4.92 | 3.0498 | done (1 h 30 min), scored (6640670) |
| S3 | A8 (edge) | `ext8k_ame_gqa_h12_lr8` | `dr77km6d` | 6639050 | `0tr5d8zk` | 8 | rebuilt, τ as trained | 5.48 | 3.1562 | done (1 h 39 min), scored (6640667) |
| S3 | A6 | `ext8k_ame_mha_h12_lr9` | `o4zldjtp` | 6639051 | `f61hxi18` | 9 | rebuilt, τ as trained | 5.57 | 3.1152 | done (1 h 42 min), scored (6640668) |
| S3 | A7 | `ext8k_ame_gqka_h12_lr9` | `upzm6cc6` | 6639065 | `oqir5gzy` | 9 | rebuilt, τ as trained | 5.59 | 3.1406 | done (1 h 42 min), scored (6640669) |
| S5a | | `std_dense_h16_lr7_v6_4gpu` | `s6i0dv6j` | 6638028 | none: pretraining, `doma3i9b`'s recipe on LEM | 7 | | 1.567 | 2.7900 (2k) | done (3 h 37 min on one node of 4 H100s, 14.5 GPU-h). Steps 1–3 equal `doma3i9b`'s bit for bit; `final_ce` 2.7900 against `doma3i9b`'s 2.7891 (+0.0009, inside the expected 0.02), mean train loss over the last 20 steps 2.7352 against 2.7344. Checkpoint `<C>/std_dense_h16_lr7_v6_4gpu_2026-12-19_05-42-40/checkpoint/6638028/0/step_7629`, export `…/export/6638028/0/step_7629` with downstream `fast` |
| S5c | | `ext8k_dense_abf_h16_lr8` | `pr5pexa1` | 6639730 | `s6i0dv6j` | 8 | base 500,000 | 2.20 | 2.7764 | done (46 min), scored (6640460) |
| S5c | | `ext8k_dense_abf_h16_lr9` | `f38czlat` | 6640717 | `s6i0dv6j` | 9 | base 500,000 | 2.21 | 2.7471 | done (46 min), scored (6641017) |
| S5c | | `ext8k_dense_abf_h16_lr10` (edge) | `4af24vvb` | 6641243 | `s6i0dv6j` | 10 | base 500,000 | 2.21 | 2.7373 | done (46 min; its node took 5 min to configure), scored (6641561) |
| S5c | | `ext8k_ame_gqa_h16_lr11` (edge) | `e5728hqp` | 6641502 | `8qox0xs1` | 11 | rebuilt, τ as trained | 2.56 | 2.8486 | done (52 min, after 18 min waiting for a 4-GPU node); scored (6641894: 24 min, after 43 min waiting for the account's GPU cap) |
| S5d | | `ctl2k_dense_h16_lr9` | `qurhkxqr` | 6641604 | `s6i0dv6j` | 9 | plain RoPE, rows of 2,049 | 1.55 | 2.7666 (2k) | done (36 min, after 20 min in the queue); step 1's loss 2.84, 2.86 at step 190; scored (6641951 at 2k, 6641952 at 8k: 7 and 4 min) |
| S5d | | `ctl2k_ame_gqa_h16_lr10` | | 6642466 | `8qox0xs1` | 10 | slopes and τ as trained, rows of 2,049 | | | submitted 14:44, from `842245c0`; scoring queued behind it: 6642467 (2k), 6642468 (8k, slopes rebuilt) |
| S4 | | `ctl2k_dense_h12_lr8` | `ppmc194y` | 6640716 | `mn4us9qy` | 8 | plain RoPE, rows of 2,049 | 3.47 | 3.0283 (2k) | done (1 h 6 min); step 1's loss 3.13, 3.27 at step 40 (the warmup to 2⁻⁸); scored (6641354 at 2k, 6641355 at 8k) |
| S4 | | `ctl2k_ame_gqa_h12_lr9` | `lcjokehc` | 6640740 | `0tr5d8zk` | 9 | slopes and τ as trained, rows of 2,049 | 3.91 | 3.1289 (2k) | done (1 h 14 min); scored (6641478 at 2k, 6641479 at 8k) |
| S5c | | `ext8k_ame_gqa_h16_lr9` | `zr5z6305` | 6640741 | `8qox0xs1` | 9 | rebuilt, τ as trained | 2.53 | 2.8799 | done (52 min), scored (6641352) |
| S5c | | `ext8k_ame_gqa_h16_lr10` | `9g0f63zl` | 6640743 | `8qox0xs1` | 10 | rebuilt, τ as trained | 2.56 | 2.8594 | done (53 min), scored (6641353) |
| S7 | F1 | `pre_ame_gqa_h12_hf16_lr8` | `rr7c09lx` | 6640751 | none: pretraining at 2k, `0tr5d8zk`'s recipe, `horizon_factor` 16 | 8 | ladder 16 … 32,784 | 3.90 | | running; step 1's loss 11.19, 7.16 at step 17. Scoring queued behind it: 6641953 (2k), 6641954 (8k, slopes as trained) |
| S7 | F3 | `pre8k_ame_gqa_h12_lr8` | `ypiqp3wb` | 6640752 | none: pretraining at 8k, `0tr5d8zk`'s recipe, long-row mix | 8 | ladder 16 … 32,772 | 5.48 | | running; step 1's loss 11.19, 7.44 at step 14. Scoring queued behind it: 6641955 |
| S7 | F4 | `pre8k_dense_h12_lr7` | `7j904zhp` | 6640754 | none: pretraining at 8k, `mn4us9qy`'s recipe, long-row mix | 7 | plain RoPE (10,000) | 4.89 | | running; step 1's loss 11.19, 8.25 at step 5. Scoring queued behind it: 6641956 |
| S7 | F2 | `ext8k_ame_gqa_h12_hf16_lr9` | | 6641959 | F1 (`rr7c09lx`), `<C>/pre_ame_gqa_h12_hf16_lr8_2026-12-19_11-09-20/checkpoint/6640751/0/step_3814` | 9 | slopes and τ as trained (`rebuild_slopes: false`, `far_tau_scale` 1) | | | queued behind F1 (`afterok`), from `57b2128e`; scoring 6641964 queued behind it |

### R4. Results at h12 (S3, S4)

Columns as R2. Every run is scored as it left the model (`L8193.rope-asis` for dense; `L8193.slopes-trained` for AME, whose export holds the slopes and τ it trained with) by `<D>/jobs/score_exports.sh` (code `a3eaef11`). Downstream `fast` comes from the run's own job. The start models are in R2. Their downstream `fast` scores: `f61hxi18` 0.5605 (LAMBADA 0.1467), `0tr5d8zk` 0.5528 (0.1463), `oqir5gzy` 0.5472 (0.1283), `mn4us9qy` 0.5780 (0.2420); `0tr5d8zk` and `oqir5gzy` were scored afterwards, by job 6638480. A control's row (S4) is scored by `<D>/jobs/score_controls.sh`: the columns at 8k zero-shot with its family's start setting (AME: slopes rebuilt, τ as trained; dense: ABF), its loss at 2k as trained (`L2049`, the 2k set at its own length), and the downstream `fast` of its own job.

| Run | Setting | Loss at 8k | Gain from context | Far copies | Near copies | Loss by position | Loss at 2k | Downstream fast (mean; LAMBADA) | P1 | P2a | P2b | P3 |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| 3a96l875 (D1, PI, 9) | L8193.rope-asis | 2.8808 [+2.8569, +2.9044] | +0.0626 [+0.0596, +0.0656] | +0.4088 [+0.3916, +0.4254] | 0.0230 | 3.035 / 2.921 / 2.949 / 2.939 / 2.908 | 3.0087 | 0.5808; 0.2534 | 4096 | 4096 | 256 | none |
| oq24tgkb (D2, NTK-by-parts, 9) | L8193.rope-asis | 2.8777 [+2.8536, +2.9010] | +0.0623 [+0.0594, +0.0654] | +0.4070 [+0.3898, +0.4241] | 0.0235 | 3.031 / 2.918 / 2.946 / 2.937 / 2.905 | 3.0071 | 0.5830; 0.2542 | 4096 | 4096 | 256 | none |
| mvfyqygr (D3, ABF, 9) | L8193.rope-asis | 2.8654 [+2.8415, +2.8890] | +0.0748 [+0.0711, +0.0785] | +0.4781 [+0.4569, +0.4993] | 0.0260 | 3.033 / 2.919 / 2.945 / 2.934 / 2.897 | 3.0069 | 0.5832; 0.2533 | 7168 | 7168 | 256 | none |
| l8wru5k9 (D4, ABF, 8) | L8193.rope-asis | 2.8641 [+2.8400, +2.8879] | +0.0758 [+0.0721, +0.0796] | +0.4774 [+0.4563, +0.4985] | 0.0265 | 3.048 / 2.925 / 2.948 / 2.934 / 2.896 | 3.0262 | 0.5797; 0.2591 | 7168 | 7168 | 256 | none |
| q8riif50 (D5, ABF, 10) | L8193.rope-asis | 2.8815 [+2.8579, +2.9047] | +0.0737 [+0.0701, +0.0773] | +0.4778 [+0.4568, +0.4986] | 0.0248 | 3.033 / 2.927 / 2.957 / 2.947 / 2.912 | 2.9994 | 0.5834; 0.2517 | 7168 | 7168 | 256 | none |
| got27tio (D6, ABF, 7) | L8193.rope-asis | 2.9068 [+2.8829, +2.9303] | +0.0766 [+0.0730, +0.0802] | +0.4838 [+0.4633, +0.5040] | 0.0279 | 3.106 / 2.973 / 2.994 / 2.978 / 2.940 | 3.0763 | 0.5710; 0.2457 | 7168 | 7168 | 256 | none |
| bzjsi29o (A1, mha, 10) | L8193.slopes-trained | 3.0548 [+3.0293, +3.0798] | +0.0208 [+0.0198, +0.0217] | +0.1553 [+0.1493, +0.1614] | 0.0084 | 3.080 / 3.020 / 3.078 / 3.089 / 3.075 | 3.1052 | 0.5565; 0.1452 | 1024 | 2048 | 256 | none |
| tb1eku9i (A2, gqka, 10) | L8193.slopes-trained | 3.0811 [+3.0557, +3.1062] | +0.0208 [+0.0198, +0.0217] | +0.1498 [+0.1437, +0.1561] | 0.0085 | 3.113 / 3.047 / 3.104 / 3.116 / 3.102 | 3.1324 | 0.5435; 0.1347 | 1024 | 4096 | 256 | none |
| hd2n7bhn (A3, gqa, 10) | L8193.slopes-trained | 3.0636 [+3.0385, +3.0888] | +0.0250 [+0.0239, +0.0261] | +0.1888 [+0.1821, +0.1959] | 0.0076 | 3.101 / 3.033 / 3.091 / 3.101 / 3.085 | 3.1174 | 0.5524; 0.1514 | 1024 | 2048 | 256 | none |
| nm3m4zxv (A4, gqa, 9) | L8193.slopes-trained | 3.0566 [+3.0312, +3.0819] | +0.0261 [+0.0250, +0.0272] | +0.1961 [+0.1890, +0.2034] | 0.0082 | 3.114 / 3.035 / 3.090 / 3.097 / 3.079 | 3.1343 | 0.5513; 0.1463 | 1024 | 2048 | 256 | none |
| pgp0vb9e (A5, gqa, 11) | L8193.slopes-trained | 3.0808 [+3.0560, +3.1056] | +0.0239 [+0.0229, +0.0250] | +0.1813 [+0.1748, +0.1883] | 0.0071 | 3.102 / 3.040 / 3.102 / 3.115 / 3.101 | 3.1110 | 0.5548; 0.1547 | 1024 | 2048 | 256 | none |
| dr77km6d (A8, gqa, 8) | L8193.slopes-trained | 3.0698 [+3.0440, +3.0955] | +0.0266 [+0.0254, +0.0277] | +0.2027 [+0.1954, +0.2104] | 0.0075 | 3.142 / 3.056 / 3.107 / 3.112 / 3.093 | 3.1663 | 0.5430; 0.1426 | 1024 | 4096 | 256 | none |
| o4zldjtp (A6, mha, 9) | L8193.slopes-trained | 3.0482 [+3.0223, +3.0735] | +0.0221 [+0.0211, +0.0231] | +0.1654 [+0.1590, +0.1719] | 0.0083 | 3.092 / 3.023 / 3.077 / 3.086 / 3.070 | 3.1227 | 0.5521; 0.1442 | 1024 | 2048 | 256 | none |
| upzm6cc6 (A7, gqka, 9) | L8193.slopes-trained | 3.0731 [+3.0477, +3.0983] | +0.0219 [+0.0209, +0.0228] | +0.1583 [+0.1520, +0.1650] | 0.0083 | 3.124 / 3.048 / 3.102 / 3.111 / 3.095 | 3.1484 | 0.5423; 0.1380 | 2048 | 4096 | none | none |
| lcjokehc (control, `gqa`, 9) | L8193.slopes-rebuilt (zero-shot); 2k as trained | 3.0834 [+3.0581, +3.1088] | +0.0188 [+0.0178, +0.0198] | +0.1787 [+0.1726, +0.1850] | -0.0108 | 3.109 / 3.050 / 3.110 / 3.120 / 3.105 | 3.1295 | 0.5543; 0.1533 | 1024 | 2048 | 256 | none |
| ppmc194y (control, dense, 8) | L8193.base500000 (zero-shot); 2k as trained | 3.8081 [+3.7872, +3.8296] | -0.2850 [-0.2896, -0.2800] | +0.1290 [+0.1173, +0.1408] | -0.2667 | 3.236 / 3.353 / 3.557 / 3.684 / 3.792 | 3.0268 | 0.5789; 0.2711 | none | 256 | none | none |

### R5. Results at h16 (S5)

Columns as R4, scored the same way. The start models are in R2 (S5b), with their downstream `fast`: `8qox0xs1` 0.6008 (LAMBADA 0.1976), `v9310pxn` 0.6092 (0.2020), `s6i0dv6j` 0.6415 (0.3268).

| Run | Setting | Loss at 8k | Gain from context | Far copies | Near copies | Loss by position | Loss at 2k | Downstream fast (mean; LAMBADA) | P1 | P2a | P2b | P3 |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| pr5pexa1 (dense ABF, 8) | L8193.rope-asis | 2.6445 [+2.6199, +2.6682] | +0.0758 [+0.0719, +0.0797] | +0.4555 [+0.4335, +0.4776] | 0.0257 | 2.795 / 2.693 / 2.720 / 2.708 / 2.674 | 2.8031 | 0.6327; 0.3241 | 7168 | 7168 | 256 | 8192 |
| f38czlat (dense ABF, 9) | L8193.rope-asis | 2.6328 [+2.6086, +2.6561] | +0.0746 [+0.0707, +0.0784] | +0.4466 [+0.4251, +0.4684] | 0.0259 | 2.764 / 2.672 / 2.702 / 2.694 / 2.662 | 2.7696 | 0.6383; 0.3254 | 7168 | 7168 | 1024 | 8192 |
| 4af24vvb (dense ABF, 10) | L8193.rope-asis | 2.6400 [+2.6164, +2.6630] | +0.0738 [+0.0699, +0.0776] | +0.4466 [+0.4253, +0.4684] | 0.0250 | 2.755 / 2.670 / 2.705 / 2.699 / 2.669 | 2.7547 | 0.6408; 0.3297 | 7168 | 7168 | 1024 | 8192 |
| zr5z6305 (`gqa`, 9) | L8193.slopes-trained | 2.8350 [+2.8097, +2.8590] | +0.0182 [+0.0174, +0.0191] | +0.1188 [+0.1136, +0.1242] | 0.0054 | 2.843 / 2.790 / 2.849 / 2.862 / 2.853 | 2.8878 | 0.5981; 0.1977 | 2048 | 2048 | 256 | none |
| 9g0f63zl (`gqa`, 10) | L8193.slopes-trained | 2.8340 [+2.8088, +2.8579] | +0.0169 [+0.0161, +0.0176] | +0.1085 [+0.1037, +0.1135] | 0.0050 | 2.823 / 2.778 / 2.840 / 2.857 / 2.850 | 2.8634 | 0.6013; 0.2098 | 2048 | 2048 | 256 | none |
| e5728hqp (`gqa`, 11) | L8193.slopes-trained | 2.8448 [+2.8200, +2.8686] | +0.0156 [+0.0149, +0.0164] | +0.0997 [+0.0951, +0.1044] | 0.0046 | 2.817 / 2.778 / 2.844 / 2.865 / 2.860 | 2.8530 | 0.6054; 0.2141 | 2048 | 2048 | 256 | none |
| qurhkxqr (control, dense, 9) | L8193.base500000 (zero-shot); 2k as trained | 3.6213 [+3.5996, +3.6431] | -0.3189 [-0.3236, -0.3139] | +0.1252 [+0.1124, +0.1378] | -0.2671 | 2.944 / 3.091 / 3.325 / 3.482 / 3.604 | 2.7696 | 0.6397; 0.3318 | none | 7168 | none | none |

Table 4 at h16 so far, `gqa` at 10 (`9g0f63zl`) against dense ABF at 9 (`f38czlat`), both extended (`context_tables.py compare`, code `845d8938`); the AME control is still to come:

| Measure | `gqa` (10) | Dense ABF (9) | Reading |
|---|---|---|---|
| Gain from context | +0.0169 | +0.0746 | R = 0.226 [0.217, 0.235]: little of it (below 0.5; h12: 0.344) |
| Far copies | +0.1085 | +0.4466 | ratio 0.243 [0.232, 0.255] (h12: 0.411) |
| Loss gap AME − dense | 0.094 at 2k, 0.201 at 8k | | grows by +0.1074 [+0.1013, +0.1133], which counts (h12: +0.084) |
| Loss at 2k against the start model | −0.0083 [−0.0091, −0.0074] (`8qox0xs1` 2.8717) | −0.0158 [−0.0167, −0.0149] (`s6i0dv6j` 2.7854) | neither counts; both improve with the extra 1B tokens |
| Loss at 2k against the control | (control training) | +0.0000 [−0.0002, +0.0002] (`qurhkxqr` 2.7696) | dense: the 8k rows cost nothing at 2k |
| Downstream `fast` (start; control) | 0.6013 (0.6008; control training) | 0.6383 (0.6415; 0.6397) | within 0.004 of the start and the control |
| Gain of the control at 8k zero-shot | (control training) | −0.3189 (ABF) | dense's whole gain comes from the 8k rows, as at h12 |
| P1 / P2a / P2b / P3, largest d passed | 2048 / 2048 / 256 / none | 7168 / 7168 / 1024 / 8192 | dense passes the passkey at 2,048 and 8,192 (0.59, 0.52; 0.42 at 4,096); AME fails it everywhere and passes nothing past 2,048 |

### R6. 32k (S6)

Table 5's trigger, 2026-12-19 13:15:

| Condition | State | Numbers |
|---|---|---|
| (a) at h16, both families' extended models gain from context (CI excludes 0) | holds | dense ABF at 9 (`f38czlat`): +0.0746 [+0.0707, +0.0784]; `gqa` at 9 (`zr5z6305`) +0.0182 [+0.0174, +0.0191], at 10 (`9g0f63zl`) +0.0169 [+0.0161, +0.0176]; every h16 extension scored so far gains |
| (b) at least 22,400 train windows of 32,769 tokens in one CPU job of at most 24 h | holds | 22,730 windows in 19 min (job 6639953, R0) |
| (c) at least 100 held-out documents of 32,769 tokens or more | **fails** | 79 (R0) |

Only (c) fails, so the plan asks Maciej whether to add an outside set of long documents for the 32k eval, PG-19's test split being the usual one. Asked on 2026-12-19 at 13:15. Without his yes, S6 is skipped on (c).

### R7. From scratch (S7)

Triggered at h12 by `gqa`'s R = 0.344 (Decisions log). Configs on `ctx_extend` (`1911f822`): `pre_ame_gqa_h12_hf16` (F1), `ext8k_ame_gqa_h12_hf16` (F2; F1's checkpoint on the command line), `pre8k_ame_gqa_h12` (F3), `pre8k_dense_h12` (F4). F3 and F4 read `<D>/data/pre8k/long_train_8193.u16`: 363,865 windows of 8,193 tokens (5.96 GB), of the 358,102 sought (110% of 325,547), from 620,000 rows of each segment (39.68M rows, 31 rounds) in 1,770 s; LEM job 6640533, code `a3eaef11`. A run reads 325,547 of them. The rows are scored as in S3: F1 at 8k zero-shot with its slopes as trained, F2–F4 as they left the model.

### Decisions log

| Date | Stage | Decision | Numbers it rests on |
|---|---|---|---|
| 2026-12-19 | S1 | The configs of `configs/ctx_extend/` inherit their start model's own config through Hydra's defaults list and add the recipe from `_ext8k.yaml`, `_ext8k_ame.yaml` or `_ctl2k.yaml`. The LR goes on the command line (`trainer.learning_rate=9`) and the W&B name follows it. It is not a `^` key: a `^` key works only in a config without `/base_schema`, and the inherited configs carry it | `test_b8_a_config_is_its_start_models_plus_the_recipe`: each composed config differs from its start model's in the recipe's keys only |
| 2026-12-19 | S1 | `far_tau_scale` is 1.0 in `_ext8k_ame.yaml` until S2 picks it, and is set there before any S3 run. A `???` would not do: OmegaConf's merge keeps a value over a `???`, so the schema's 1.0 would stay in silently | |
| 2026-12-19 | S1 | P2's queried value sits exactly d tokens before the target, where the plan said "the pair nearest to d": every sample then has the same distance | |
| 2026-12-19 | S2 | **AME start setting: slopes rebuilt for 8,193, τ as trained** (`rebuild_slopes: true`, `far_tau_scale: 1.0`; `2507c98b`). Table 1, step 1: it has the lowest loss at 8k, averaged over the three h12 models' windows, and every other setting is worse with a CI that excludes 0. Steps 2 and 3 do not come into play. Scaling τ on heads 7–11 copies more from far back but costs loss everywhere, the 2k set included | `context_tables.py settings`: loss at 8k 3.2154 (rebuilt); trained +0.0028 [+0.0014, +0.0042]; τ × 1.25 +0.0067 [+0.0063, +0.0071]; × 1.5 +0.0261; × 2 +0.0736. Far-copy gain 0.134 (rebuilt), 0.021 (trained), 0.182 / 0.211 / 0.236 (τ × 1.25 / 1.5 / 2) |
| 2026-12-19 | S3 | **Dense's RoPE method: ABF (base 10,000 → 500,000).** Table 2: ABF has the lowest loss at 8k, but the differences do not count (below 0.022), so step 2 decides. ABF's gain from context is the larger, with a CI that excludes 0. The LR band step 2 also asks for does not exist yet, since it comes from D4/D5; that does not matter here, because ABF is also step 3's tie-break. D4 and D5 run ABF at 8 and 10 | `context_tables.py compare`, D3 − D2 / D3 − D1: loss at 8k −0.0122 [−0.0136, −0.0110] / −0.0154 [−0.0169, −0.0141]; gain +0.0125 [+0.0113, +0.0139] / +0.0122 [+0.0110, +0.0137]; far copies +0.071 / +0.069; loss at 2k −0.0002 / −0.0019. P1 at 7,168: 0.86 against 0.47 (NTK) and 0.40 (PI) |
| 2026-12-19 | S3 | **A family's best LR is the one with the lowest loss at 8k**, the long-document measure that tables 1 and 2 also use, scored in float64 by `eval_context.py`. W&B's `final_ce` (bf16, packed 8k rows) does not decide. By it, **`gqa`'s best LR is 9**, which is on the grid's edge. So `gqa` runs once more at 8, and `mha` and `gqka` rerun at 9 (A6, A7); all three were submitted together. If 8 turns out best, `mha` and `gqka` run at 8 as well. Lower LRs keep more of the 2k loss, so the 2k loss orders the three LRs the other way | loss at 8k 3.0566 (9), 3.0636 (10), 3.0808 (11); at 2k 3.1343, 3.1174, 3.1110. A5 − A4: +0.0242 [+0.0223, +0.0260] at 8k, −0.0233 at 2k; A5 − A3: +0.0173 at 8k. W&B `final_ce`: 3.1250, 3.1113, 3.1064 |
| 2026-12-19 | S3 | **Dense's best LR is 8**, by the same rule, and 8 is on the grid's edge, so ABF runs once more at 7 (D6). 8 and 9 are close at 8k, but 9 is much better at 2k | loss at 8k 2.8641 (8), 2.8654 (9), 2.8815 (10); D3 − D4 +0.0013 [+0.0005, +0.0021]; at 2k 3.0262, 3.0069, 2.9994. W&B `final_ce`: 3.0010, 2.9854, 2.9795 |
| 2026-12-19 | S5b | S5b's AME zero-shot at h16 runs before S4 picks the layout, for both grouped layouts (`8qox0xs1` gqa, `v9310pxn` gqka). Table 1 at h16 has to be settled before S5c's AME runs, and this way it is. If S4 picks `gqa` or `gqka`, one of the two jobs was not needed (about 2.5 GPU-h); row 3 of table 3 needs both | jobs 6638557, 6638558 |
| 2026-12-19 | S3, S5a | D1–D3 and S5a go in while S2 runs. Neither depends on S2's pick: D1–D3 are dense, and S5a pretrains dense h16 from scratch, which S5 needs whatever the layout. That saves about 1.5 h (D1–D3) and 4 h (S5a) of waiting. S5a's config is `configs/standard/dense_h16_4gpu.yaml` from `ame_main` (recipe v6, merged into `ctx_extend` as `950a74cc`) | `test_s5a_the_lem_dense_h16_v6_config_is_doma3i9bs_but_for_the_cluster` (`92251fa2`): common, model and training equal `doma3i9b`'s config but for the cluster, the data paths, the checkpointing, the token counts and downstream scoring; the same holds against `doma3i9b`'s logged W&B config |
| 2026-12-19 | S5b | **AME's start setting at h16: slopes rebuilt, τ as trained**, the same as at h12, so S5c's AME runs use `_ext8k_ame.yaml` as it is. Table 1, step 1, picks it whichever layout S4 chooses: for `8qox0xs1` (`gqa`), for `v9310pxn` (`gqka`) and for both together, every other setting is worse with a CI that excludes 0 | `context_tables.py settings` (R2, S5b): both together rebuilt 2.9398; trained +0.0022 [+0.0009, +0.0034]; τ × 1.25 +0.0081; × 1.5 +0.0298; × 2 +0.0876 |
| 2026-12-19 | S5c | Dense's first h16 extension, ABF at 8, goes in before S3 ends. S5c runs dense at h12's best LR and one step lower: that is 8 and 9 if D6 (7) loses, 7 and 8 if it wins, so 8 is needed either way | job 6639730, `pr5pexa1` |
| 2026-12-19 | S6 | The builder for 32,769 runs now, while S3–S5 train, so that S6's trigger can be settled as soon as S5 is scored. Condition (c) already fails, so S6 runs only if Maciej adds an outside eval set, and the doc asks him about it only if (a) and (b) both hold. (b) needs this build, and (a) needs S5c. The build uses CPUs only, at most about 1 GPU-h if it runs on the GPU node | (c): 79 held-out documents of ≥ 32,769 tokens (R0), table 5 asks for 100 |
| 2026-12-19 | S3 | **Dense's best LR stays 8.** The edge run at 7 (D6) is worse at 8k, and the difference counts. The edge rule ran once, so the grid ends here. Dense's LR band is the difference between its two best LRs, 8 and 9: 0.0010 in gain and 0.0007 in far copies. The control `ctl2k_dense_h12` and S5c's second dense run (9, one step lower than 8) go in now | `context_tables.py compare` D6 − D4: loss at 8k +0.0427 [+0.0416, +0.0439], at 2k +0.0500; gain +0.0007 [+0.0004, +0.0011]. D3 − D4: gain −0.0010, far copies +0.0007 |
| 2026-12-19 | S3 | **`gqa`'s best LR stays 9.** The edge run at 8 (A8) has the higher loss at 8k, so the grid ends. AME's LR band is the difference between `gqa`'s two best LRs, 9 and 10: 0.0011 in gain, 0.0073 in far copies. The layouts compare at 9: A4 (`gqa`), A6 (`mha`), A7 (`gqka`) | A8 − A4: loss at 8k +0.0131 [+0.0124, +0.0139], at 2k +0.0320; gain +0.0005 [+0.0003, +0.0007]. A3 − A4: gain −0.0011, far copies −0.0073 |
| 2026-12-19 | S4 | **AME layout: `gqa`** (table 3, row 4). Row 1: every layout gains, with a CI that excludes 0 (0.022–0.026). Row 2: neither grouped model falls further behind `mha`. `gqa` gains more than `mha` and loses less of its 2k gap at 8k; `gqka`'s gain and gap are level with `mha`'s. Row 3: `gqka` is not better than `gqa`: it gains less, by more than the LR band, and its loss at 8k is higher. `gqa` also copies the most from far back. S5c runs `gqa` alone, and S5a needs no `mha` pretraining | `context_tables.py compare` at 9. `gqka` − `mha`: gain −0.0002 [−0.0006, +0.0001], gap at 8k − gap at 2k −0.0008 [−0.0020, +0.0005], far copies −0.0071. `gqa` − `mha`: gain +0.0040 [+0.0036, +0.0043], gap −0.0032 [−0.0045, −0.0018], far copies +0.0307. `gqka` − `gqa`: gain −0.0042 [−0.0046, −0.0038], loss at 8k +0.0165 [+0.0153, +0.0176], far copies −0.0378 |
| 2026-12-19 | S4 | **S7 runs:** the trigger holds at h12, since `gqa`'s R is below 0.5: R = 0.344 [0.332, 0.355]. Table 3's row 1 does not hold, so S7 does not have to come before S5's AME runs. Both go on side by side. The rest of the h12 verdict waits for the controls | `context_tables.py compare` A4 (`gqa`, 9) − D4 (dense ABF, 8): gain 0.0261 against 0.0758; far-copy ratio 0.411 [0.395, 0.425] |
| 2026-12-19 | S7 | S7's windows for pretraining at 8k are built before S4 settles the trigger. The h12 numbers so far put R near 0.34 (`gqa` at 9: gain 0.0261; dense at 8: 0.0758), below the trigger's 0.5, and F3 and F4 cannot start without about 325,000 windows. The build uses CPUs only. S4 still decides the trigger; nothing of S7 trains before it does | R4: `nm3m4zxv`, `l8wru5k9` |
| 2026-12-19 | S7 | S7's configs, for the `gqa` layout. F1 adds only `common.attention.ame.horizon_factor: 16` to `0tr5d8zk`'s config. F2 is S3's `gqa` extension, but from F1 and with `rebuild_slopes: false`, at `gqa`'s best LR (9). F3 and F4 change only the length (8,193 × 128 rows), the long-row mix and the eval rows (2,048 of 8,192). F4 also takes F3's checkpointing (resume after a requeue, an export, downstream `fast`), because `mn4us9qy`'s config writes no export and the eval scripts read one. F3 and F4 keep pretraining's data seed (123); only F1–F2 pair with `0tr5d8zk` in init and data | `test_s7_a_config_is_its_start_recipe_plus_what_s7_changes`, `test_s7_f1s_ladder_reaches_16_contexts` (`1911f822`): F1's ladder equals the 8k ladder to 0.04% |
| 2026-12-19 | S5c | At h16, dense's 9 beats 8 at 8k, so 9 is on the edge of the h16 grid (8, 9), and the edge rule runs dense once more at 10 | `context_tables.py compare` `f38czlat` (9) − `pr5pexa1` (8): loss at 8k −0.0116 [−0.0127, −0.0107], at 2k −0.0335; gain −0.0012 [−0.0015, −0.0010] |
| 2026-12-19 | S5c | At h16, `gqa`'s 10 has the lower loss at 8k than its 9, by 0.0010 with a CI that just excludes 0, so 10 is on the edge of the h16 grid (9, 10). The edge rule runs `gqa` once more at 11 | `context_tables.py compare` `9g0f63zl` (10) − `zr5z6305` (9): loss at 8k −0.0010 [−0.0019, −0.0001], at 2k −0.0244; gain −0.0014 [−0.0015, −0.0012], far copies −0.0103 |
| 2026-12-19 | S4 | **h12 verdict (table 4): AME uses little of the 8k context.** `gqa` (9) against dense ABF (8), both extended: R = 0.344 [0.332, 0.355], below 0.5. Its far copies are 0.411 [0.395, 0.425] of dense's. AME's loss gap to dense grows from 0.108 at 2k to 0.193 at 8k, by +0.084 [+0.079, +0.090], which counts: AME falls further behind with context. At 2k neither extension costs beyond the band. AME: +0.0030 [+0.0019, +0.0041] against its start, +0.0048 [+0.0046, +0.0050] against its control. Dense: −0.0024 [−0.0035, −0.0013] against its start, −0.0006 [−0.0008, −0.0004] against its control. Downstream `fast`: AME 0.5513 (start 0.5528, control 0.5543), LAMBADA 0.146 (0.146, 0.153); dense 0.5797 (0.5780, 0.5789), LAMBADA 0.259 (0.242, 0.271). Probes: AME passes P1 to 1,024 and P2a to 2,048, dense both to 7,168; both pass P2b only at 256 and P3 nowhere. The controls show where the gains come from. AME's control (2k rows, scored at 8k with rebuilt slopes) gains 0.0188, 72% of its extension's, and the 8k rows add the rest: +0.0072 [+0.0069, +0.0076]. Dense's control loses 0.285 from context with ABF, so all of dense's gain comes from training on 8k rows | `context_tables.py compare`: A4 − D4; A4 − `lcjokehc` (8k); D4 − `ppmc194y` (8k); the 2k rows paired, by `compare` of code `845d8938` (a control's 2k file alone). Downstream from each export |
| 2026-12-19 | S5c | **Dense's best LR at h16 is 9**: the edge run at 10 has the higher loss at 8k, so 9 is inside the grid (8, 9, 10), which ends. Dense's h16 LR band (9 and 10): 0.0008 in gain, 0.0000 in far copies. S5d's dense control runs at 9 | `context_tables.py compare` `4af24vvb` (10) − `f38czlat` (9): loss at 8k +0.0072 [+0.0061, +0.0084], at 2k −0.0149; gain −0.0008 [−0.0010, −0.0005]. Loss at 8k: 2.6445 (8), 2.6328 (9), 2.6400 (10) |
| 2026-12-19 | S5c | **`gqa`'s best LR at h16 is 10**: the edge run at 11 has the higher loss at 8k, by +0.0108, so 10 is inside the grid (9, 10, 11), which ends. `gqa`'s h16 LR band (10 and 9): 0.0014 in gain, 0.0103 in far copies. S5d's AME control runs at 10 | `context_tables.py compare` `e5728hqp` (11) − `9g0f63zl` (10): loss at 8k +0.0108 [+0.0100, +0.0117], at 2k −0.0104; gain −0.0012 [−0.0014, −0.0011], far copies −0.0088 |
| 2026-12-19 | S6 | S6's trigger: (a) and (b) hold, (c) fails (R6). Table 5 has Maciej decide this case, so he was asked whether to add PG-19's test split as the 32k eval set. Until he says yes, S6 does not start, and nothing in S5, S7 or S8 waits on it | R6 |
| 2026-12-19 | S1 | K2 passes although its step 1 is 0.447 above `mn4us9qy`'s last loss, over the 0.3 line. The line was there to catch a broken load, which starts near 10. ABF changes every RoPE frequency before step 1, and the 8k rows are new to the model, so a jump is expected. The load is strict, and by step 30 the loss is at 3.06. S2's zero-shot of the base-500,000 model gives the same jump without any training | K2: 3.4375 at step 1, 3.11 at step 15, 3.0625 at step 30; `_strict_except_banks` |

### Log

Dated lines: what was submitted, what failed and why, what was re-run.

- 2026-12-19: S0's copy of `f61hxi18`, entropy `srun` jobs 54492 and 54493 (R0).
- 2026-12-19 04:32: the long-document builder for 8,193, queued twice under one lock: LEM job 6637873 (an H100 node's 16 CPUs, 4 h limit) started first and wrote both files in 23 min; its CPU twin 6637872 (`plgrid-lem-cpu`, 8 h limit, still pending) finds the lock and exits when it starts.
- 2026-12-19 05:10–05:15: S1 smoke runs, submitted in two halves from `a3eaef11` (cemetery branches `smoke_ext8k_*_2026-12-19_05-1*`): K5 6637957, K1 6637967, K2 6637970, K3 6637972, K4 6637973 (pending for a 4-GPU node). A first K1 submit stopped at compose time: `+infrastructure.slurm.exclude` clashes with the `exclude: r16-11` the start configs already carry, so no override is needed.
- 2026-12-19 05:21: S2's four jobs from `<D>/jobs/s2_submit.sh` (code `a3eaef11`), one H100 each, every setting with `--holdout2k --probes`: 6637980 (`f61hxi18`), 6637981 (`oqir5gzy`), 6637982 (`0tr5d8zk`), 6637983 (`mn4us9qy`). Results go to `<D>/eval/<W&B id>/L8193.<setting>.*`.
- 2026-12-19 05:25: S2 for `f61hxi18` again as 6637990: 6637980 scored the long windows of the first setting, then failed at the 2k set. The export was trained on entropy, so its config names entropy's FineWeb; the job now passes LEM's copy (`--holdout-eval-path`).
- 2026-12-19 05:40: K4 started after 25 min in the queue and passed (R1).
- 2026-12-19 05:42–05:45: S5a 6638028 (`std_dense_h16_lr7_v6_4gpu`, from `92251fa2`), D1 6638029, D2 6638031, D3 6638034 (from `a3eaef11`).
- 2026-12-19 06:52: S2 done: AME jobs 1 h 27 min each (5 settings; about 18 min a setting, 10 of them P3), dense 30 min (4 settings), so about 5 GPU-h in all, not 2.
- 2026-12-19 06:53–06:55: A1 6638414, A2 6638418, A3 6638419, A4 6638423, A5 6638424, from `2507c98b`.
- 2026-12-19 07:16: D1–D3 done (1 h 30 min each); scored by 6638530–6638532 (8 min each). Start models' downstream: job 6638480 (`0tr5d8zk`, `oqir5gzy`; `--no-wandb`, files in their exports).
- 2026-12-19 07:27: D4 6638553 (ABF, 8), D5 6638554 (ABF, 10), from `2507c98b`.
- 2026-12-19 07:32: S5b, AME: 6638557 (`8qox0xs1`), 6638558 (`v9310pxn`), from `<D>/jobs/s5b_ame_submit.sh` (code `a3eaef11`). The h16 configs for S5c and S5d are on `ctx_extend` (`91dabeff`): `ext8k_dense_abf_h16`, `ctl2k_dense_h16`, `ctl2k_ame_gqa_h16`, `ctl2k_ame_gqka_h16`. The job scripts are in `scripts/ctx_extend_jobs/`.
- 2026-12-19 08:37: A1–A5 done (1 h 40 min each); scored by 6638859–6638863 (19 min each).
- 2026-12-19 08:56–08:57: A8 (edge) 6639050 (`gqa`, 8), A6 6639051 (`mha`, 9), A7 6639065 (`gqka`, 9), from `462b39ce`.
- 2026-12-19 09:00: D4, D5 done (1 h 30 min); scored by 6639092, 6639093. 09:07: D6 (edge) 6639207 (dense ABF, 7).
- 2026-12-19 09:26: S5a done (R3). 09:27: S5b, AME, done (6638557, 6638558; 1 h 52 min each); S5b, dense: 6639694 (`s6i0dv6j`, plain RoPE and ABF, `--holdout2k --probes`), from `<D>/jobs/s5b_dense_submit.sh` (`aac04f4d`). S5c: 6639730 (dense ABF h16, 8), from `aac04f4d`, 4 GPUs.
- 2026-12-19 09:33: 6639952, downstream `fast` of the h16 AME start models `8qox0xs1` and `v9310pxn` (`src.core.downstream --no-wandb`, files in their exports), as 6638480 did at h12.
- 2026-12-19 09:36: S6's builder for 32,769 (`--needed 20352`, 954 × 32 × 2/3; the builder seeks 110%, 22,388 windows), queued twice under the lock `<D>/data/lock_build_32769` as at 8k: 6639953 (an H100 node's 16 CPUs, 6 h limit) and 6639954 (`plgrid-lem-cpu`, 32 CPUs, 24 h limit; the 8k twin waited 4 h 22 min there), code `a3eaef11` (the builder is unchanged since `8754ece9`).
- 2026-12-19 09:46: S5b done: 6639694 (dense, 19 min) and 6639952 (downstream of the h16 AME start models, 9 min); R2. The 32k builder runs as 6639953 (started 09:36, GPU node r12-4); its twin 6639954 waits.
- 2026-12-19 09:55: the 32k builder 6639953 done in 19 min (R0); its twin 6639954 started at 09:47, found the lock and exited.
- 2026-12-19 10:15: S5c dense ABF h16 at 8 (`pr5pexa1`) done (46 min); scored by 6640460.
- 2026-12-19 10:29: S7's long windows for pretraining at 8k (F3, F4): the builder for 8,193 with `--needed 325547` (3,815 × 128 × 2/3; it seeks 358,102) and `--skip-eval`, into `<D>/data/pre8k/` so that `long_train_8193.u16`, which S5's runs read, stays as it is; queued twice under the lock `<D>/data/lock_build_pre8k`: 6640533 (an H100 node's 16 CPUs) and 6640534 (`plgrid-lem-cpu`), code `a3eaef11` (now passed as `CODE_COMMIT`).
- 2026-12-19 10:37–10:40: A8, A6, A7 (1 h 39–42 min) and D6 (1 h 30 min) done; scored by 6640667 (A8), 6640668 (A6), 6640669 (A7), 6640670 (D6). S7's build runs as 6640533.
- 2026-12-19 10:50: D6 scored; dense's best LR stays 8. S4: 6640716 (`ctl2k_dense_h12`, 8). S5c: 6640717 (dense ABF h16, 9). Both from `b54f3fd1`.
- 2026-12-19 11:00: A6, A7, A8 scored (18 min each). `gqa`'s best LR stays 9; table 3 picks `gqa`; S7's trigger holds (Decisions log). 11:02–11:03: S4: 6640740 (`ctl2k_ame_gqa_h12`, 9). S5c: 6640741 (`gqa` h16, 9), 6640743 (`gqa` h16, 10). All from `b54f3fd1`.
- 2026-12-19 10:59: S7's build 6640533 done in 30 min (R7); its CPU twin 6640534 found the lock and exited.
- 2026-12-19 11:09–11:10: S7: F1 6640751, F3 6640752, F4 6640754, from `1911f822`. F2 goes in when F1 is done.
- 2026-12-19 11:37: S5c dense h16 at 9 (`f38czlat`) done (46 min); scored by 6641017 (10 min). 11:51: S5c dense h16 at 10 (edge), 6641243, from `cfedd862`.
- 2026-12-19 11:55–11:58: S5c `gqa` h16 at 9 and 10 done (52, 53 min) and the dense h12 control (1 h 6 min); scored by 6641352 (`zr5z6305`), 6641353 (`9g0f63zl`), 6641354 and 6641355 (`ppmc194y`, from `<D>/jobs/score_controls.sh`, a copy of `868ee479`'s).
- 2026-12-19 12:16: the `gqa` h12 control done (1 h 14 min); scored by 6641478 (2k) and 6641479 (8k). The dense control's two jobs took 5 and 3 min.
- 2026-12-19 12:25: `zr5z6305` and `9g0f63zl` scored (23 min each). 12:26: S5c `gqa` h16 at 11 (edge), 6641502, from `cfedd862`.
- 2026-12-19 12:38: the `gqa` h12 control scored (6641478, 6641479: 6 and 13 min). 12:43: dense h16 at 10 (`4af24vvb`) done (46 min), scored by 6641561; `gqa` h16 at 11 (6641502) started on the node it freed. `scripts/context_tables.py`'s `compare` now takes a control's 2k file alone (`845d8938`, shipped to `<D>/code/845d8938` for the tables; the eval jobs keep `a3eaef11`).
- 2026-12-19 13:06: `4af24vvb` scored (6641561, 10 min after 17 min in the queue). 13:07: S5d: 6641604 (`ctl2k_dense_h16`, 9), from `6500bb62`.
- 2026-12-19 13:35: `e5728hqp` done (52 min); its scoring is 6641894. 13:27: the dense h16 control (6641604) started.
- 2026-12-19 13:50–13:56: the account (`plgllmefficont3`) is at its cap of 32 GPUs: another user's array of 45 one-GPU tasks holds 25 and has 20 more pending, with a higher priority than this plan's jobs (age 35 against 13; fair share equal). 6641894 waits on `MaxGRESPerAccount`, so every later job here waits for that array's queue to drain. To lose no time between a run's end and its scoring, the scoring of each running run is queued behind it with `afterok` (`scripts/ctx_extend_jobs/score_after.sh`, `57b2128e`): 6641951–6641952 (`qurhkxqr`), 6641953–6641954 (F1), 6641955 (F3), 6641956 (F4). S7's F2 went in as 6641959, held until F1 ends well (`DEPEND=afterok:6640751 submit_ctx.sh`), and its scoring as 6641964.
- 2026-12-19 14:02: the dense h16 control (`qurhkxqr`) done (36 min); scored by 6641951 and 6641952 (from 14:21; 7 and 4 min). 14:18–14:42: `e5728hqp` scored (6641894: 24 min, after 43 min waiting for the account's cap). `gqa`'s best h16 LR is 10 (Decisions log). 14:44: S5d: 6642466 (`ctl2k_ame_gqa_h16`, 10), from `842245c0`; its scoring, 6642467–6642468, queued behind it. The other user's array now holds 9 GPUs.
- 2026-12-19: the local CPU gate runs in the pixi env (torch 2.7.1, as pinned). The conda env first used has torch 2.9.0, under which two bit-for-bit tests fail on every branch, `ame_main` included: `test_ame_gates.py::test_without_gates_the_h4_model_is_the_pre_gate_model_bit_for_bit` and `test_dense_gates.py::…[qk_norm_shift]`.
