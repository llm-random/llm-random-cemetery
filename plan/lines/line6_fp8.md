# Line 6: FP8 training

## Human

One switch, off by default: FP8 matmuls in the hidden layers, optionally the output layer too. Now: the 4-GPU speed sweep up to 1.5B is written and waits for launch. On 2 GPUs FP8 was not faster at our sizes: 7% slower per step at h12, 5% at h16, even at h20, 3% faster at h24. It uses 13-19% less memory.

- [x] FP8 switch: attention and FFN layers in FP8; embeddings, output layer and MoE stay bf16
- [x] h12 trains with FP8 on 2 GPUs, saves and resumes
- [x] FP8 against bf16 on the GPU: errors as expected for FP8
- [x] Speed at h12, h16, h20 and h24 (2 GPUs)
- [x] Works with Muon, document masking, looping and MoE
- [x] Option: the output layer in FP8 too (as the nanoGPT speedrun does); checked on CPU only
- [ ] 4-GPU speed sweep, bf16 vs FP8 vs FP8 with the output layer, h12 to 1.5B: written, not launched
- [ ] h12 FP8 run: written, not launched

**Needs Janek:**
- Launch the 4-GPU speed sweep: 15 short runs of 4 GPUs, a few minutes each (about 6 GPU-hours). Speed only; each run copies its data to the node's own disk, so slow storage can't stall it.
- The output-layer FP8 test has only run in CPU emulation; its GPU test runs the first time someone runs the tests on a GPU node.
- Is the h12 FP8 run worth it? It costs 7% more time than the baseline for the same steps and only shows whether FP8 hurts the loss. Better decided after the sweep. The config is ready.
- Lem storage was very slow today: loading the full FineWeb ran over 10 minutes without finishing, and reading batches stalled for 2 minutes at a time. Any run on lem may crawl until that clears, FP8 or not. My test runs used a small copy on the node's own disk.
- The dropless MoE branch moves torch to 2.11; the FP8 library has to move with it, or FP8 breaks there.
- The test runs are not in W&B: copying the W&B key to lem was blocked, so they only logged to files.

**Last change:** added FP8 for the output layer and the 4-GPU sweep configs; with FP8 off, local losses are still unchanged.

## AI

Line 6 is one task: FP8 training with torchao's float8 (torchao 0.11.0, torch 2.7.1). The
survey row is in `documents/notes/pretraining_switches.md`.

### Status

| # | Task | Status | What landed |
| --- | --- | --- | --- |
| 1 | FP8 training | done | Top-level `float8: {recipe, fsdp_float8_all_gather, head}` (absent = off, all keys required). `main.convert_to_float8` before compile and `fully_shard`; `main.add_float8_precompute`, an optimizer post-step hook, for float8 all-gather. `checkpointing.plain_float8_weights` keeps checkpoints plain. Configs `jm/feature/h12_fp8` (tensorwise, no float8 all-gather), `h12_fp8_dev` (the job's 300-step check), `h12_profile_fp8` and `h12_profile_fp8_muon` (speed, any H via `common.h`). Tests `tests/test_float8.py` (GPU), `tests/test_distributed.py::test_float8_all_gather_checkpoint_loads_anywhere` (CPU). Measured in lem job 6470130 (2 x H100, 2026-11-30). |
| 1b | FP8 LM head, 4-GPU sweep | written, sweep not launched | `float8.head`: also converts `head.linear` and compiles the head (`compile_blocks(_full)` leaves it eager). `jm/feature/fp8_sweep_4gpu` (h12-h24) and `fp8_sweep_4gpu_h30` (1.52B, micro 16), each bf16 / FP8 hidden / FP8 hidden + head; `scripts/fineweb_local_subset.py` copies 2 FineWeb files to the node's NVMe in the job preamble. Both pass `run_exp.expand_and_check` (12 + 3 points). |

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

### 4-GPU sweep (written, not launched)

`fp8_sweep_4gpu`: H in {12, 16, 20, 24} x {bf16, FP8 hidden, FP8 hidden + head}, all
tensorwise without float8 all-gather; micro 32 x 1024 per GPU (batch 128), 200 steps,
kernel profile at steps 12-13 (lines in the W&B `output.log`), tags `fp8_dev`, `fp8_sweep`.
`fp8_sweep_4gpu_h30` repeats the 3 variants at h30 (1.52B) with micro 16 (batch 64): micro
32 is estimated at ~85 of 94 GiB in bf16, from h24's 56 GiB on 2 GPUs. The preamble is lem.yaml's plus
`scripts/fineweb_local_subset.py`, which copies 2 evenly spaced FineWeb files (~1 GB) to
`$TMPDIR_LOCAL`; the train loader reads them with `holdout_rows` 8192. Launch, from the
worktree or after merging:

```
pixi run python run_exp.py --config-path configs/jm/feature --config-name fp8_sweep_4gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name fp8_sweep_4gpu_h30
```

Read it as the 2-GPU table: median `train/step_time` and `train/mfu` over steps 50-199.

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
all-gather). FP8 counts no extra FLOPs, so `n_steps` 50_000 and LR 10 stay. It composes and
passes `check_point`. Launch:

```
pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_fp8
```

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
- `float8.head` has run only in CPU emulation and a CPU dry run (28 vs 29 linears on h4,
  head compiled); the sweep is its first GPU run, and `tests/test_float8.py` its first GPU
  test. If torchao's per-step scales cost too much there, the next step is modded-nanogpt's
  fixed-scale head (`torch._scaled_mm` with constant input and gradient scales).
- The job's runs logged to stdout, not W&B (copying the key to lem was blocked); logs are in
  the job's `fp8_dev/logs/` on lem.
