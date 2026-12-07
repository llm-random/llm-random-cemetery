# Line 6: FP8 training

## Human

One switch, off by default: FP8 matmuls in the hidden layers, optionally the output layer too. Now: speed measured on 4 GPUs up to 1.5B. FP8 is slower for small models and about 7% faster from h24 up: +9% per step at h12, +5% at h16, even at h20, -7% at h24 and h30 (with the output layer). It uses 15-20% less memory.

- [x] FP8 switch: attention and FFN layers in FP8; embeddings, output layer and MoE stay bf16
- [x] h12 trains with FP8 on 2 GPUs, saves and resumes
- [x] FP8 against bf16 on the GPU: errors as expected for FP8
- [x] Speed at h12, h16, h20 and h24 (2 GPUs)
- [x] Works with Muon, document masking, looping and MoE
- [x] Option: the output layer in FP8 too (as the nanoGPT speedrun does): worth 1-2% more from h20 up, nothing below
- [x] 4-GPU speed sweep, bf16 vs FP8 vs FP8 with the output layer, h12 to 1.5B
- [x] h12 FP8 run, same tokens as the h12 baseline: done, and FP8 hurt the loss (unstable after ~8k steps)

**Needs Janek:**
- The h12 FP8 run (with the output layer in FP8) trained badly: it matched the baseline for ~5k steps, then grew unstable and finished at loss 3.42 against 3.11. Don't use FP8 for real runs until a fix is found. Next: the same run with the output layer back in bf16 (written, ready to launch). If it is stable, FP8 is worth revisiting at h24 and up; if not, drop it.
- Speed for reference: FP8 only pays from about h24 up, and then about 7% per step.
- Most of FP8's gain is eaten by the library's per-step scaling: at h24-h30 the matrix multiplies get 1.75x faster, but the scaling work gives back about 80% of that. Fixed scales, as the nanoGPT speedrun uses, could roughly double the gain. That is a bigger change; say if you want it.
- The output-layer FP8 numerics test has only run in CPU emulation (it trained fine in the sweep); its GPU test runs the next time someone runs the tests on a GPU node.
- Lem storage was very slow today: loading the full FineWeb ran over 10 minutes without finishing, and reading batches stalled for 2 minutes at a time. Any run on lem may crawl until that clears, FP8 or not. My test runs used a small copy on the node's own disk.
- The dropless MoE branch moves torch to 2.11; the FP8 library has to move with it, or FP8 breaks there.
- The test runs are not in W&B: copying the W&B key to lem was blocked, so they only logged to files.

**Last change:** 4-GPU sweep done (15 runs, 2026-11-30): FP8 breaks even at h20, -7% per step at h24 and h30 with the output layer in FP8.

## AI

Line 6 is one task: FP8 training with torchao's float8 (torchao 0.11.0, torch 2.7.1). The
survey row is in `documents/notes/pretraining_switches.md`.

### Status

| # | Task | Status | What landed |
| --- | --- | --- | --- |
| 1 | FP8 training | done | Top-level `float8: {recipe, fsdp_float8_all_gather, head}` (absent = off, all keys required). `main.convert_to_float8` before compile and `fully_shard`; `main.add_float8_precompute`, an optimizer post-step hook, for float8 all-gather. `checkpointing.plain_float8_weights` keeps checkpoints plain. Configs `jm/feature/h12_fp8` (tensorwise, no float8 all-gather), `h12_fp8_dev` (the job's 300-step check), `h12_profile_fp8` and `h12_profile_fp8_muon` (speed, any H via `common.h`). Tests `tests/test_float8.py` (GPU), `tests/test_distributed.py::test_float8_all_gather_checkpoint_loads_anywhere` (CPU). Measured in lem job 6470130 (2 x H100, 2026-11-30). |
| 1b | FP8 LM head, 4-GPU sweep | done (jobs 6471906, 6471909) | `float8.head`: also converts `head.linear` and compiles the head (`compile_blocks(_full)` leaves it eager). `jm/feature/fp8_sweep_4gpu` (h12-h24) and `fp8_sweep_4gpu_h30` (1.52B, micro 16), each bf16 / FP8 hidden / FP8 hidden + head; `scripts/fineweb_local_subset.py` copies 2 FineWeb files to the node's NVMe in the job preamble. Both pass `run_exp.expand_and_check` (12 + 3 points). |

### What is converted

- `convert_to_float8_training` with a filter: `nn.Linear` modules under `encoder.blocks.`,
  not under `.experts.`, both dims divisible by 16 (`_scaled_mm`). That is q, k, v, o, the
  output gate's `g_proj` and the FFN's three matrices: 7 per block, 8 with the output gate
  (h12: 84). The embedding, the head's linear, MoE experts and router (a bare Parameter) and
  the loop's concat injection stay bf16. h_balanced dims are multiples of 64, so the
  divisibility rule skips nothing today.
- `head: true` also converts `head.linear` (h12: 50304 x 768, 27% of the step's FLOPs; 9% at
  h24, 6% at h30). modded-nanogpt's speedrun runs its LM head in FP8, with fixed scales
  rather than torchao's per-step ones. The head is then compiled too: `compile_blocks_full`
  compiles only the blocks, and eager float8 casts run unfused.
- Parameter roles don't change: `Float8Linear` is an `nn.Linear` and keeps the weight
  Parameter (with float8 all-gather it wraps it in a new one, before the optimizer is built).
- It needs an sm89+ GPU; `convert_to_float8` raises otherwise, so CPU runs can't turn it on.
- Off, nothing changes: `tiny_local` on CPU gives 202 `train/loss` lines byte-identical to
  9c8f036f.

### Recipes, FSDP2 and checkpoints

- `recipe: tensorwise`: one scale per tensor; e4m3 forward, e5m2 gradients. `rowwise`: a
  scale per row, e4m3 everywhere, power-of-2 scales. torchao allows float8 all-gather with
  tensorwise only.
- `fsdp_float8_all_gather: true` is torchtitan's path: FSDP2 all-gathers FP8 weights, and
  `precompute_float8_dynamic_scale_for_fsdp` computes every weight's scale in one all-reduce
  after each step. It runs as an optimizer post-step hook, registered after the checkpoint
  load and after QK-Clip's hook, so a scale never comes from pre-load or pre-clip weights;
  before the first step torchao computes it on the fly. That replaces the planned trainer
  edit: `trainer.py` is untouched.
- Float8 all-gather puts a torchao subclass under each weight's DTensor. DCP pickled it,
  and the resume failed on `weights_only` (seen in the job). `plain_float8_weights` saves
  the plain tensor (same storage, so DCP's in-place load still fills the parameter): FP8
  checkpoints have bf16's format, and either kind of run loads either. Optimizer state was
  already plain (`zeros_like` drops the subclass).
- The default in `h12_fp8` is tensorwise without float8 all-gather: fastest at h12 (below),
  and its numerics are FP8's usual. Float8 all-gather costs 7% at h12 and 1% at h16, and
  breaks even at h20 and h24: halving the all-gather bytes doesn't pay for its extra work at
  these widths (not profiled further).
- torchao warns that FSDP runs should set `force_recompute_fp8_weight_in_bwd`. Left off:
  it only bounds the memory of saved FP8 weights (1 byte per parameter), and FP8 already
  lowers the peak.

### Numerics (GPU test)

`tests/test_float8.py`, skipped without an sm89+ GPU. A converted h12 FFN up-projection
(768 x 2304, 4 x 1024 tokens) against the bf16 layer on the same weights, as SQNR; 3 seeds
gave the same numbers to 0.1 dB:

| | output | input grad | weight grad |
| --- | --- | --- | --- |
| tensorwise | 28.6 dB | 24.5 dB | 24.5 dB |
| rowwise | 28.6 dB | 28.5 dB | 28.5 dB |

The test asserts > 25 dB on the output and > 20 dB on the gradients. A second test checks
the converted set on an h4 model with the output gate, with and without the head.

LM head (`test_head_logits_and_loss_match_bf16`, 768 -> 50304, unit-RMS input, through
cross-entropy): not yet run on a GPU. Its thresholds come from torchao's CPU emulation
(`emulate=True`), which matched the GPU's FFN numbers above to 0.1 dB:

| | logits | input / weight grad | CE loss, bf16 vs FP8 |
| --- | --- | --- | --- |
| tensorwise, init weights | 28.6 dB | 31.6 / 31.6 dB | 11.2294 vs 11.2281 |
| tensorwise, weights x 8 (peaked softmax) | 28.6 dB | 22.8 / 22.8 dB | 30.348 vs 30.309 |
| rowwise, init weights | 28.6 dB | 31.6 / 31.5 dB | 11.2199 vs 11.2175 |

It asserts > 25 dB on the logits, > 20 dB on the gradients and a loss within 0.01.

### Speed

`h12_profile_fp8` with `common.h` set, 2 x H100, FSDP2, `compile_blocks_full`, micro 32 x
1024 per GPU, batch 64, 200 steps. Median `train/step_time` and `train/mfu` over steps
50-199 (after compile warm-up), rank 0, stdout logger. Peak is `torch.cuda.max_memory_allocated`.

| H | bf16 | tensorwise | tensorwise + float8 all-gather | rowwise |
| --- | --- | --- | --- | --- |
| 12 | 100.0 ms, MFU 28.3%, 20.9 GiB | 107.2 ms (+7%), 26.4%, 18.2 GiB | 114.8 ms (+15%), 24.6%, 18.2 GiB | 126.4 ms (+26%), 22.4%, 18.1 GiB |
| 16 | 167.7 ms, 33.9%, 29.9 GiB | 176.7 ms (+5%), 32.2%, 25.1 GiB | 178.8 ms (+7%), 31.8%, 25.1 GiB | 203.9 ms (+22%), 27.9%, 24.9 GiB |
| 20 | 270.0 ms, 37.5%, 41.6 GiB | 269.0 ms (-0.4%), 37.7%, 34.2 GiB | 267.3 ms (-1.0%), 37.9%, 34.2 GiB | 317.2 ms (+17%), 31.9%, 33.8 GiB |
| 24 | 400.1 ms, 41.3%, 56.3 GiB | 389.0 ms (-2.8%), 42.5%, 45.7 GiB | 388.9 ms (-2.8%), 42.5%, 45.7 GiB | not run |

Where the time goes at h12 (`trainer.kernel_profile=true`, steps 12-13,
`scripts/kprof_agg.py`): the FP8 matmuls take 25.6 ms per step against bf16's 37.9, but the
compiled scaling kernels (abs-max reductions, then scale and cast for every input, weight
and gradient, fused by Inductor) grow from 22.5 to 40.5 ms, with 1,128 launches instead of
372. Casts cost tokens x width and matmuls tokens x width², so FP8 pays only on wide layers:
from about h20 here.

These runs read 2 FineWeb Arrow files copied to the node's NVMe, because Lustre was too
slow today (Open issues); no loader stalls showed on that data. MFU is on the
bf16 peak, as `src/core/mfu.py` now says, so FP8 runs compare with bf16 ones; on FP8's own
peak (2x) the numbers would halve.

### 4-GPU sweep

Jobs 6471906 (h12-h24) and 6471909 (h30), 2026-11-30, W&B tag `fp8_sweep`. Median
`train/step_time` and `train/mfu` over steps 50-199 (rank 0), peak from each run's
`output.log`. Each run on its own node. No NaNs or tracebacks.

| H | bf16 | FP8 hidden | FP8 hidden + head |
| --- | --- | --- | --- |
| 12 | 100.1 ms, MFU 28.3%, 20.4 GiB | 109.3 ms (+9.2%), 25.9%, 17.7 GiB | 109.1 ms (+9.0%), 25.9%, 17.5 GiB |
| 16 | 167.2 ms, 34.0%, 29.0 GiB | 176.6 ms (+5.7%), 32.2%, 24.2 GiB | 175.5 ms (+5.0%), 32.4%, 24.0 GiB |
| 20 | 267.0 ms, 37.9%, 40.2 GiB | 267.0 ms (0.0%), 37.9%, 32.7 GiB | 264.3 ms (-1.0%), 38.3%, 32.5 GiB |
| 24 | 405.6 ms, 40.7%, 54.0 GiB | 385.5 ms (-5.0%), 42.9%, 43.4 GiB | 378.8 ms (-6.6%), 43.6%, 43.0 GiB |
| 30 (micro 16) | 371.2 ms, 41.2%, 41.9 GiB | 349.9 ms (-5.7%), 43.8%, 34.4 GiB | 346.4 ms (-6.7%), 44.2%, 34.2 GiB |

Kernel profiles (steps 12-13, `scripts/kprof_agg.py`), ms per step:

| | matmuls bf16 -> FP8 + head | compiled scale/cast kernels bf16 -> FP8 + head |
| --- | --- | --- |
| h12 | 38.5 -> 22.3 | 22.6 -> 47.4 |
| h16 | 71.9 -> 44.2 | 39.2 -> 76.9 |
| h24 | 206.9 -> 109.6 | 89.7 -> 168.6 |
| h30 | 196.4 -> 112.2 | 71.1 -> 139.6 |

- FP8 matmuls are 1.5x (h12) to 1.75x (h24-h30) faster, but torchao's dynamic scaling
  (an abs-max pass, then scale and cast, for every input, weight and gradient) gives back
  about 80% of the saving even at h30. The gain levels off near 7%.
- The head adds 1-2 points from h20 up and nothing below: at h12 its matmul saves 4.3 ms
  and its casts cost 6.6 ms. Its backward casts the full logits gradient (tokens x 50304)
  twice; modded-nanogpt avoids the abs-max pass there with a fixed gradient scale.
- The next lever is fixed or delayed scales (modded-nanogpt), which drop the abs-max
  passes but keep the casts; not estimated beyond "part of the 80%".
- Seen on the side: eager softmax/cross-entropy takes ~10 ms per step at micro 32 (5 at
  micro 16), in bf16 too: 10% of h12's step. A fused or compiled loss would help small
  models whatever the precision.
- h30 at micro 16 peaked at 41.9 GiB in bf16, so micro 32 would likely have fit (~80 GiB).
- `run_exp` reported "Failed to get job ID from sbatch output" for both launches, yet both
  were submitted: sbatch took longer than `wait_for_job_id`'s 3 x 0.5 s. Check `squeue`
  before resubmitting after that message.

Setup:

`fp8_sweep_4gpu`: H in {12, 16, 20, 24} x {bf16, FP8 hidden, FP8 hidden + head}, all
tensorwise without float8 all-gather; micro 32 x 1024 per GPU (batch 128), 200 steps,
kernel profile at steps 12-13 (lines in the W&B `output.log`), tags `fp8_dev`, `fp8_sweep`.
`fp8_sweep_4gpu_h30` repeats the 3 variants at h30 (1.52B) with micro 16 (batch 64). The
preamble is lem.yaml's plus `scripts/fineweb_local_subset.py`, which copies 2 evenly spaced
FineWeb files (~1 GB) to `$TMPDIR_LOCAL`; the train loader reads them with `holdout_rows`
8192. Launched with:

```
pixi run python run_exp.py --config-path configs/jm/feature --config-name fp8_sweep_4gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name fp8_sweep_4gpu_h30
```

### Combinations

h12, 100 steps each on 2 GPUs, FP8 tensorwise without float8 all-gather unless noted;
bf16 alongside for scale. All trained without NaNs or recompiles.

| Combination | bf16 | FP8 |
| --- | --- | --- |
| `compile_blocks_full` (h12's mode) | every run above | every run above |
| Muon (split Newton-Schulz) | 103.4 ms | 109.6 ms; with float8 all-gather 117.1 ms |
| Document masking | 101.0 ms | 106.0 ms |
| Loop (8 blocks, 2 x 4-block core) | 98.3 ms | 107.3 ms (56 linears) |
| MoE (`_ff_layer: moe`, throwaway config) | 153.4 ms | 159.2 ms (48 linears: attention only) |

- Muon with float8 all-gather: the weight subclass unwraps every op, in place ones too,
  so Muon's `_foreach` updates and the momentum buffers work unchanged. No fix needed.
- Nothing is rejected at build time.

### h12 run

`configs/jm/feature/h12_fp8.yaml`: `h12_chinchilla` plus `float8` (tensorwise, no float8
all-gather, head on: the setting meant for h24+). Token-matched: the composed config differs
from `h12_chinchilla` only in `float8` and the run name and tags, so the same 50_000 x 64 x
1024 = 3.28B tokens, data, LR 10, schedule and eval. It is a loss check, not a speed run:
expect ~9% more time per step. It passes `run_exp.expand_and_check`. Launch:

```
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_fp8
```

Result (W&B `w2zxsg78`, job 6484829, 2026-12-02): unstable. Against the LR-10 baseline
`kiu7rawb` (`h12_chinchilla`, 2026-11-20; the W&B configs differ only in `float8` and
switch keys added since, all off), per 2k-step window:

| steps | train loss base / FP8 | grad norm base / FP8 (FP8 max) |
| --- | --- | --- |
| 2-4k | 3.922 / 3.972 | 0.220 / 0.233 (0.45) |
| 8-10k | 3.537 / 3.661 | 0.156 / 0.539 (1.51) |
| 20-22k | 3.377 / 3.806 | 0.178 / 2.454 (6.99) |
| 40-42k | 3.298 / 4.129 | 0.259 / 5.209 (49.45) |
| 48-50k | 3.129 / 3.623 | 0.228 / 6.617 (113.57) |

`final_ce` 3.4187 against 3.1063; no NaNs; 109.5 ms per step against 100.9. Loss rises
during the stable-LR phase from ~12k. The residual stream stops growing (norms 0.2-0.7x the
baseline's at 45k, in every block); the last block's FFN update is relatively large
(1.7-2.1x the baseline's ratio at 10-20k). Cause not isolated: the FP8 head (e5m2 logits
gradient under one per-tensor scale), tensorwise scaling of the hidden layers, or both.

Next: `configs/jm/feature/h12_fp8_no_head.yaml`, the same with `head: false` (composed config
differs from `h12_chinchilla` only in `float8` and the run name and tags; passes
`run_exp.expand_and_check`). The FP8 head is the first suspect: published FP8 recipes
(e.g. DeepSeek-V3) keep the output head in bf16. The h12_fp8 divergence showed by 8-10k
steps (grad norm 3x baseline), so the first ~10k steps already answer it.

In the job, `h12_fp8_dev` (its 300-step child) trained, saved at steps 99, 199 and 299,
evaluated in the loop, and resumed from step 199 with matching losses, both with and without
float8 all-gather.

### Open issues

- torch 2.11 (`jm_moe_dropless`, not landed) keeps torchao 0.11.0, which is built for torch
  2.7. The torchao pin has to move with torch when that branch lands; FP8 is untested there.
- Lustre on lem, 2026-11-30: `load_from_disk` of the full FineWeb (12,990 Arrow files) ran
  over 10 minutes without finishing; it mapped about 1 file per second, and once loaded the
  loader stalled ~2 minutes every 20-25 steps reading rows. A cached reload of the same files
  took 0.1 s. Any lem run would see it; it is not FP8's.
- On 2 GPUs, building the downstream `Evaluator` loads every lm-eval task's dataset even
  with its intervals at 0 (`_refuse_generative_tasks_on_multi_gpu`); in the job that took
  over 5 minutes before the first step. `h12_fp8_dev` drops the evaluator. `h12_fp8` keeps
  `h12_chinchilla`'s.
- Not run with FP8: `compile_blocks`, `compile_model`, and no compile. FP8 for MoE experts
  (their own grouped matmuls) is not in this line.
- `float8.head` trained on GPU in the sweep (no NaNs), but its numerics test
  (`test_head_logits_and_loss_match_bf16`) has only run in CPU emulation; run
  `pytest tests/test_float8.py` on a GPU node once.
- The job's runs logged to stdout, not W&B (copying the key to lem was blocked); logs are in
  the job's `fp8_dev/logs/` on lem.
