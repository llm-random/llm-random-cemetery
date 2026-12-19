# GDN-2 baseline for AME: plan

**Status (2026-12-18): this plan is done. GDN-2 is built on branch `gdn2_baseline` (`0642aac2`), not merged and not pushed.** The layer, its options, the configs of three layouts and the tests are there ([records](#records)). All five smokes passed ([table D](#validation)), at h12 on one H100 (alone and mixed with dense or AME layers) and at h16 on four. On the same H100s a step takes 1.5 to 1.7 times as long as a dense step, though it needs 12 to 19% fewer FLOPs ([step 9](#records)); a whole h16 run on four H100s would take about 5.5 hours. No learning rate is tuned and no full run has been made; what comes next, each on Maciej's go, is in [after this plan](#after-this-plan). **12-19:** [raising pure GDN-2's MFU](#raising-pure-gdn-2s-mfu) was measured on one LEM H100. Four changes in `gdn2.py` on today's stack would take h12 from 17.8% to 19.8% MFU and h16 from 20.2% to 22.4%; beyond that, the lever is fla's kernel.

AME needs a baseline from the sub-quadratic family it competes with. This plan builds Gated DeltaNet-2 (GDN-2; Hatamizadeh, Choi, Kautz, arXiv 2605.22791) as an attention type of the H-balanced model, alone and mixed with dense or AME layers, and tests it on the CPU and on GPUs. The training runs and the comparison come after it ([after this plan](#after-this-plan)).

## Decisions

| # | Decision | From |
|---|---|---|
| 1 | Only GDN-2: no Gated DeltaNet v1, no KDA, no Mamba | Maciej, 2026-12-15 |
| 2 | Our H-balanced model (`n_blocks = H`, `dmodel = 64H`), with `dff` lowered until the model has the standard dense model's active parameters | Maciej, 2026-12-15 |
| 3 | Pure GDN-2 and hybrids through `mix` | Maciej, 2026-12-15 |
| 4 | Heads: `H/2` heads with key and value dim 128, so key width = value width = `dmodel` | proposed 12-15, not objected |
| 5 | A new registry type, `gdn2`. The stubs `gated_deltanet`, `mla` and `mamba2` stay as they are | default |
| 6 | The layer follows the paper and NVIDIA's reference where the two public implementations differ: SiLU output gate, Xavier-uniform init with gain 2^-2.5 | default |
| 7 | Hybrids built: GDN-2 + dense 3:1 and GDN-2 + AME 3:1 (`every_4th`). The 1:1 layouts get a `dff` below but no config | default |
| 8 | The kernel is `chunk_gdn2` from `fla-core` 0.6.1, read from a hash-pinned folder on `PYTHONPATH`. This plan does not touch `pixi.toml`, `pixi.lock` or any cluster environment | default |
| 9 | Recipe configs are LEM configs, parallel to `configs/standard/`. Tests and smokes run on entropy | default |
| 10 | fla 0.6.1 and Triton 3.3.1 stay. The 8-warp variants of fla's two state kernels are left out, because Triton cannot compile them for bf16 inputs on an H100 ([record of 12-16](#records)) | Maciej, 2026-12-16 |

"default" is my choice, not yet confirmed. Change the row before running the goal.

## The layer

GDN-2 replaces the attention sublayer of a block. The block's pre-norm, residual add and feed-forward are unchanged. With `x` the normed input, `d = dmodel`, `n = 128` the head dim and `h = d / n` heads:

```
q~, k~, v = SiLU(conv(W_q x)), SiLU(conv(W_k x)), SiLU(conv(W_v x))   causal depthwise conv, kernel 4, no bias
q, k      = q~ / sqrt(|q~|^2 + 1e-6),  k~ / sqrt(|k~|^2 + 1e-6)       per head
g         = -exp(A_log[head]) * softplus(W_f2 W_f1 x + dt_bias)       log-decay per key channel, < 0, fp32
b, w      = sigmoid(W_b x), sigmoid(W_w x)                            erase gate per key channel, write gate per value channel
S_t       = (I - k_t (b_t * k_t)^T) Diag(exp g_t) S_(t-1) + k_t (w_t * v_t)^T     S is n x n per head, fp32, S_0 = 0
o_t       = S_t^T q_t / sqrt(n)
y         = W_o [ RMSNorm(o_t) * SiLU(W_g2 W_g1 x + c) ]              RMSNorm per head, one weight vector of n, eps 1e-5
```

`*` is elementwise. Per token the order is: decay the state, read it at `b * k` (the erase), write `w * v` minus that read at `k`, then read at `q`. With `b = w` a scalar the rule is KDA's; with a scalar decay too it is Gated DeltaNet v1's.

| Parameters per layer | Shape | Count |
|---|---|---|
| `q_proj`, `k_proj`, `v_proj`, `o_proj` | `d x d` each | `4 d^2` |
| `b_proj`, `w_proj` (the two gates, full rank) | `d x d` each | `2 d^2` |
| `f_proj` (decay, low rank through `n`) | `n x d`, `d x n` | `256 d` |
| `g_proj` (output gate, low rank through `n`, bias on the second) | `n x d`, `d x n`, `d` | `257 d` |
| three convolutions | `[d, 1, 4]` each | `12 d` |
| `A_log`, `dt_bias`, the RMSNorm weight | `h`, `d`, `n` | `h + d + n` |
| **Total** | | `6 d^2 + 526 d + h + 128` |

That is 3,943,046 at h12, 6,830,216 at h16 and 10,503,818 at h20, against dense attention's 1,769,508, 3,145,776 and 4,915,260. The matmul weights are `6 d^2 + 512 d`.

Where the sources differ:

| | Paper (Fig. 1, D.5) | NVIDIA `lit_gpt/gdn2.py` | fla 0.6.1 `fla/layers/gdn2.py` | Here |
|---|---|---|---|---|
| Output gate | SiLU | SiLU | sigmoid | SiLU; `output_gate: sigmoid` is an option |
| Init of the linear layers | Xavier uniform, gain 2^-2.5, zero bias | the same | PyTorch's default | Xavier uniform, gain 2^-2.5, zero bias |
| Heads | 16 x 128 at `d = 2048`: a state of `128 d` per layer | 16 x 128 at `n_embd = 2304` | free | `d / 128` heads of 128: a state of `128 d`, as the paper |
| `A_log`, `dt_bias` in weight decay | not stated | flagged, but the script decays everything | flagged out | not decayed |
| Feed-forward width | — | 2.69 x `n_embd` pure, 2.94 x hybrid | — | matched to dense, below |

What else is fixed:

- **Init.** The layer is built inside the block's `component_init_rng`, like every attention type. The convolutions keep PyTorch's default, as in both references. `A_log = log U(1, 16)` per head; `dt_bias` is the inverse softplus of `dt`, `dt` log-uniform in [0.001, 0.1]; the RMSNorm weight is 1. The registry's `init_scale` is not used. The embedding, feed-forward, norms and head keep the H-family init.
- **No position code.** No RoPE and no ALiBi: order comes from the recurrence and the convolutions. `seq_len`, `rope_base` and `rope_scale_freqs` are ignored.
- **Options block** `attention.gdn2`: `head_dim` (default `dmodel // kv_heads`, which is 128 in the H family; must divide `dmodel` and be at most 256, the kernel's limit), `conv_size` (4), `output_gate` (`silu` or `sigmoid`), `backend` (`auto`, `kernel` or `reference`).
- **The stack-wide switches** `qk_norm` and `shift` do not apply: the layer normalizes q and k itself and mixes neighbours with its convolutions. A stack with a `gdn2` layer and either switch set is a build error that says to set it in the `gqa` or `ame` block.
- **Two paths for the recurrence.** `reference`: our own PyTorch loop over tokens, for the CPU and as the oracle. `kernel`: fla's chunked Triton kernel, CUDA only, imported at the first CUDA forward and never at module import. `auto` picks by device. Both normalize q and k inside, keep the state in fp32 and return the input dtype.
- **Cost for `src.core.mfu`.** `attention_score_flops_per_token` returns `3 * (6 h n^2 + 24 d)`, whatever the sequence length: three `n x n` contractions per head and token (erase read, write, read) and the three convolutions, tripled for the backward as for dense. The kernel's extra within-chunk work is not counted. `A_log` and `dt_bias` go in `no_weight_decay_parameters`.

## Matching the feed-forward

Rule: `common.dff` is the multiple of 32 that brings the model's active parameters closest to the standard dense model's of the same `H` (`configs/standard/dense_h{H}.yaml`). Active parameters are counted as `tests/test_ame_gates.py::_active_parameters` does: every parameter, and one row of each AME bank. One `dff` for the whole stack.

| Layout | `mix` | h12 `dff` | h16 `dff` | h20 `dff` | Parameters against dense (h12 / h16 / h20) |
|---|---|---|---|---|---|
| pure GDN-2 | none | 2144 | 2912 | 3680 | +0.232% / +0.213% / +0.190% |
| GDN-2 + dense 3:1 | `{type: gqa, layers: every_4th}` | 2368 | 3200 | 4032 | +0.053% / +0.049% / +0.044% |
| GDN-2 + AME 3:1 | `{type: ame, layers: every_4th}` | 2368 | 3200 | 4032 | +0.058% / +0.053% / +0.048% |
| GDN-2 + dense 1:1 (no config) | `{type: gqa, layers: every_2nd}` | 2592 | 3488 | 4384 | −0.125% / −0.115% / −0.103% |
| GDN-2 + AME 1:1 (no config) | `{type: ame, layers: every_2nd}` | 2592 | 3488 | 4384 | −0.115% / −0.106% / −0.095% |

Exact totals the tests pin (dense: 183,454,896 / 354,715,392 / 620,351,920):

| Layout | h12 | h16 | h20 |
|---|---|---|---|
| pure GDN-2 | 183,880,008 | 355,470,464 | 621,531,080 |
| GDN-2 + dense 3:1 | 183,552,546 | 354,888,480 | 620,621,890 |
| GDN-2 + AME 3:1 | 183,561,834 | 354,904,992 | 620,647,690 |

The feed-forward ends at 2.79 to 2.88 x `dmodel` for pure GDN-2 and 3.08 to 3.15 x for the 3:1 hybrids. NVIDIA's released 1.3B configs sit at 2.69 x (pure) and 2.94 x (1:1 hybrid).

Parameters are matched; training FLOPs are not, because GDN-2 has no term that grows with the sequence. At 2048 tokens, by `src.core.mfu`'s count:

| Layout | h12 | h16 | h20 |
|---|---|---|---|
| dense (reference) | 1,095,303,168 | 2,221,670,400 | 3,964,600,320 |
| pure GDN-2 | 892,477,440 (−18.5%) | 1,861,091,328 (−16.2%) | 3,401,195,520 (−14.2%) |
| GDN-2 + dense 3:1 | 941,856,768 (−14.0%) | 1,948,876,800 (−12.3%) | 3,538,360,320 (−10.8%) |
| GDN-2 + AME 3:1 | 941,884,416 (−14.0%) | 1,948,925,952 (−12.3%) | 3,538,437,120 (−10.7%) |

The numbers come from the standard models built on the meta device plus the layer formula above (2026-12-15). Step 6 measures them on the real layer and pins them in tests.

## Hybrids

`mix` already expresses them: the base type is `gdn2`, the mix type replaces every 4th layer.

| Layout | Attention layers at h12 / h16 / h20 | The other type's settings |
|---|---|---|
| GDN-2 + dense 3:1 | 3, 7, 11 / 3, 7, 11, 15 / 3, 7, 11, 15, 19 | dense v3: `gqa: {qk_norm: true, shift: true}`, RoPE on |
| GDN-2 + AME 3:1 | the same | AME v5: `ame: {shift: true, bank_init_std: 1.0e-4, read_gate: elementwise, gate_activation: sigmoid}`, `trainer.bank_lr_ratio: 4.0`, the banks on the memory-parallel path |

The layer order matches the paper's hybrid: GDN-2 first, attention last in each group. The paper's hybrid is 1:1 with a 2K attention window, which is full attention at our 2048 tokens.

## The kernel

| | |
|---|---|
| Package | `fla-core` 0.6.1 (flash-linear-attention's kernels, MIT; tag `v0.6.1` = `d753aa9`, 2026-12-03) |
| Wheel | `https://files.pythonhosted.org/packages/fb/7a/895d31c3ae543ddd517ec44c09c15740ada20e589156778096a8650214a0/fla_core-0.6.1-py3-none-any.whl` |
| sha256 | `e8834fdee5f7886e9bc71923916d0e6c3bb2a3ff8ce4538dcc16d1f4190f2dd7` |
| Needs | `einops`, `packaging`. No `transformers` (the full `flash-linear-attention` package needs >= 5.6.2; we pin 4.56.2) |
| `einops` 0.8.2 | `https://files.pythonhosted.org/packages/2a/09/f8d8f8f31e4483c10a906437b4ce31bdf3d6d417b73fe33f1a8b59e34228/einops-0.8.2-py3-none-any.whl`, sha256 `54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193` |
| Call | `fla.ops.gdn2.chunk_gdn2(q, k, v, g, b, w, use_qk_l2norm_in_kernel=True)`, tensors `[B, T, heads, 128]`, `g` in fp32 |

Read from the source and the wheel on 2026-12-15:

- `packaging` 26.0 is in our environment, `einops` and `fla` are not. Both wheels are pure Python.
- Importing `fla` imports `triton` and reads the GPU's name and capability. So it is imported lazily, in the training process, and never on macOS.
- The chunk size is fixed at 64. Our 2048 tokens are 32 chunks.
- `chunk_gdn2` is `@torch.compiler.disable`: under `compile_blocks_full` it runs uncompiled, and the rest of the block compiles as five graphs around it ([record](#records)).
- Upstream's own test accepts a 0.005 error ratio between the kernel and the token loop, for outputs and gradients. The same bound is used here.
- NVIDIA's `GatedDeltaNet-2` repository is under a non-commercial license. It was read for hyperparameters. No code is copied from it.

Open before step 1, and what it found:

- Whether the kernel is correct on torch 2.7.1 with Triton 3.3.1 on an H100. **It is, in fp32 and in bf16, once the 8-warp variants of two of its kernels are left out** ([decision 10](#decisions)). Upstream supports Triton >= 3.3 but recommends >= 3.9 on Hopper (the H100's generation), and names GDN-2 for illegal memory accesses on older Triton with Blackwell.
- Its behaviour under bf16 autocast, `compile_blocks_full` and FSDP2. **None of the three breaks it** (step 8): compiled blocks compute what uncompiled ones do, and under FSDP2 on two GPUs the losses stay within 0.006 of one GPU's.
- Its start-up cost. **About 2 minutes for the first call of every process on an H100, 1.7 of them compiling.** Triton 3.3.1's `autotune` cannot cache its results, so every job tunes again. fla has a cache of tuned configs of its own, off by default (`FLA_CACHE_MODE`, `FLA_CONFIG_DIR`).

Why a folder and not the lock: `pixi.lock` is pinned at format v6 (`tests/test_repo_hygiene.py`), and every pixi we have rewrites it to v7 and re-solves. Declaring the two packages is the first item [after this plan](#after-this-plan).

## Implementation plan

**Goal:** branch `gdn2_baseline` holds the `gdn2` attention type (layer, reference recurrence, kernel path), its options and schema, matched configs for three layouts, and CPU and GPU tests. The kernel is checked against the reference on an entropy H100, and five short training smokes have run.

**Done when:**
- Step 1's gate passed and table A is filled in. Or it failed: then its record, the failing output and the options are in this file and in the report, and no later step was done.
- The CPU gate has 0 failed and 0 errors, with no more skips than the baseline of step 1. The slow CPU tests have 0 failed. `black --check` is clean.
- `pytest -m gpu tests/test_gdn2.py` on one entropy H100 has 0 failed.
- The five smokes ran. Tables A to D are filled in; a smoke that failed is recorded with its log lines.
- This file's status says what was built, at which commit.
- Nothing is pushed to origin. `ame_main` gained only doc commits. `pixi.toml`, `pixi.lock` and the cluster environments are unchanged.

**Rules:**
- Never change the session's working directory. Reach the worktree by absolute path and `git -C`. Run pytest and black in a subshell: `(cd ~/code/nano-gdn2 && ~/code/nano/.pixi/envs/default/bin/python -m pytest …)`.
- This file is edited in `~/code/nano` and committed on `ame_main`, staging only your own hunks, then cherry-picked onto `gdn2_baseline`. Other sessions keep uncommitted work in `~/code/nano` (on 12-15: `scripts/free_gpus.sh`, `documents/presentations/` and two notes); check `git status` first, it is not yours.
- Do not merge `gdn2_baseline` into `ame_main`. Push nothing to origin; the cemetery snapshot that `run_exp.py` pushes is fine.
- GPU work is on entropy only, as `mstefaniak`, at most 8 GPU-hours in all and 4 GPUs per job. The jobs are the probe, the GPU tests and the five smokes. No LR grid and no full training run. Use `sbatch`, check each job about 2 minutes after the submit, cancel only jobs this plan submitted.
- The smokes log to stdout. If a W&B key is ever needed, it goes on stdin, never into argv or a file.
- Do not edit `pixi.toml`, `pixi.lock`, a cluster's `PIXI_HOME` or `configs/_cluster/*`. The kernel lives in `~/gdn2_tools/pylib`, on the laptop and on entropy.
- Import fla; do not copy its code into the repo. Copy nothing from NVIDIA's repository.
- Every existing config must build the model it builds today: the existing tests hold that, and they are not loosened. `src/product_keys/` belongs to another team.
- The decisions above are final. If the code contradicts this plan, or a gate fails, stop and ask Maciej.

### Steps

1. **Set up, record a baseline, pass the kernel gate.**
   - Create the worktree: `git -C ~/code/nano worktree add ~/code/nano-gdn2 -b gdn2_baseline ame_main`. Symlink the gitignored `~/code/nano/data` and `~/code/nano/data_eval` into it.
   - On the untouched tree, run the CPU gate (`pytest -m "not gpu and not slow and not network"`), the slow CPU tests (`-m "slow and not gpu and not network"`) and `black --check --extend-exclude='\.ipynb$' .`. Record passed, skipped and failed. `pytest.ini` already passes `-q`; a second `-q` hides the summary line. If the laptop is throttled, use the CPU-only job recipe on h100a (`~/ame_export_tools/gate.sbatch`).
   - Write `scripts/gdn2_pylib.sh <dir>`: it downloads the two wheels above, checks their sha256, and unpacks them into `<dir>` (a wheel is a zip). Build `~/gdn2_tools/pylib` locally and copy it to entropy's `~/gdn2_tools/pylib` through one ssh session.
   - Locally, with that folder on `PYTHONPATH` and the pixi python: does `import fla.ops.gdn2` work on a CPU-only machine without `transformers`? Record the answer and the warnings.
   - Write `scripts/gdn2_kernel_probe.py` (torch and fla only) and run it on one entropy H100. It prints the torch, Triton and fla versions, the GPU and the hardware flags fla derived, then compares `chunk_gdn2` with `naive_recurrent_gdn2`:
     - inputs as upstream's test builds them: unit-norm q and k, `v ~ 0.5 N(0, 1)`, `g = logsigmoid(N(0, 1))` in fp32, `b, w ~ U(0, 1)`, `use_qk_l2norm_in_kernel=True`;
     - shapes `[2, 2048, 6, 128]`, `[1, 200, 2, 128]` (not a multiple of 64) and `[2, 64, 2, 32]`;
     - fp32 and bf16 inputs, and once under `torch.autocast`;
     - the output and the gradient of each of the six inputs, as upstream's error ratio;
     - two identical calls: are the results bitwise equal;
     - time of the first call (compile and autotune), then forward plus backward per call and the peak memory at the training shapes `[32, 2048, 6, 128]`, `[32, 2048, 8, 128]` and `[16, 2048, 10, 128]` in bf16.
   - **Gate.** Pass: the import works, nothing crashes, every fp32 ratio is below 0.005, and the bf16 output ratio is below 0.02. Fill in table A. If it fails, record the output, stop, and ask Maciej with the options: a newer Triton in a separate environment, an older or newer fla, or a chunked PyTorch path without Triton.
2. **`src/core/gdn2.py`: the recurrence.** `gdn2_reference(q, k, v, g, b, w)` is the token loop of the equations above, in `promote_types(dtype, float32)`, differentiable by autograd. `fla/ops/gdn2/naive.py` shows the same order of operations. `gdn2_recurrence(…, backend)` picks the path, imports the kernel on first use, and is `@torch.compiler.disable`. Tests, on the CPU:
   - the loop equals the state equation written with explicit matrices, in float64 to 1e-10;
   - gate semantics with unit keys and no decay: the same key written twice with `b = 1` reads back only the second value, with `b = 0` the sum; `w = 0` writes nothing; with `b = 0` the output is the decayed sum in closed form;
   - float64 in gives float64 out, and the state never drops below fp32;
   - `backend: kernel` on the CPU is an error that names CUDA; a missing fla on the kernel path is an `ImportError` that names `scripts/gdn2_pylib.sh`.
3. **The layer, `GatedDeltaNet2`,** with the shared constructor contract and the options above. Parameter names as in the table, so `q_proj`, `q_heads` and `kv_heads` exist for `get_model_dimensions`. Tests:
   - state-dict names and shapes, and the count `6 d^2 + (4 n + 14) d + h + n` at two sizes;
   - it builds under `torch.device("meta")`;
   - init: every linear weight inside the Xavier bound for gain 2^-2.5, the bias zero, `A_log` and `dt_bias` in their ranges, the same seed gives the same weights;
   - causality: changing token `t` leaves every output before `t` bitwise unchanged and changes the output at `t`;
   - `output_gate: sigmoid` keeps the parameters and changes the output;
   - under CPU bf16 autocast the forward is finite and `g` stays fp32.
4. **Registry, options, schema.** `"gdn2": _build_gdn2` in `ATTENTION_TYPES`, `_GDN2_OPTIONS` in `_TYPE_OPTIONS`, `gdn2: Any = None` in `AttentionSchema`, the module docstring. Tests:
   - `tests/test_attention_registry.py`: `REAL` gains `gdn2`, `PLANNED` is unchanged;
   - an unknown option, a `head_dim` that does not divide `dmodel`, and one above 256 are build errors that name the key;
   - a stack-wide `qk_norm` or `shift` with a `gdn2` layer is the build error described above; set in the `gqa` or `ame` block it reaches only those layers;
   - the h4 config builds with `type: gdn2` on the meta device, and each of the three layouts builds the expected layer classes;
   - each layout trains on the CPU: one backward, every parameter has a gradient.
5. **Cost and optimizer.** Tests:
   - `parameter_groups` puts `A_log` and `dt_bias`, and nothing else of the layer, in the undecayed group;
   - `model_flops_per_token` of an h4 `gdn2` model equals 6 x its 2-D weights outside embeddings plus `3 * (6 h n^2 + 24 d)` per layer, computed by hand in the test;
   - dense and AME models report the FLOPs they reported before.
6. **Configs, `configs/gdn2/`,** each a copy of its `configs/standard/` twin with the attention block, `dff`, names and tags changed. Learning rate 2^-8 as a starting value, marked as not tuned.
   - Recipes, LEM, 1 GPU: `gdn2_h12`, `gdn2_dense31_h12`, `gdn2_ame31_h12`, `gdn2_h16`, `gdn2_dense31_h16`, `gdn2_ame31_h16`.
   - 4-GPU twins of the three h16 files, inheriting them as `dense_h16_4gpu.yaml` does (the AME hybrid as `ame_h16_4gpu.yaml` does).
   - Smokes, entropy, stdout logger, `requeue: false`, flattened as `configs/ame_gate/dense_h16_Aelem_sig_4gpu_entropy_lr7.yaml` is:
     `smoke_gdn2_h12_entropy`, `smoke_gdn2_dense31_h12_entropy`, `smoke_gdn2_ame31_h12_entropy` (1 GPU, 150 steps, 38 warmup steps as the real recipe), `smoke_gdn2_h16_4gpu_entropy`, `smoke_gdn2_ame31_h16_4gpu_entropy` (4 GPUs, 60 steps, 20 warmup steps). Each puts `~/gdn2_tools/pylib` on the job's `PYTHONPATH` by restating the cluster's `infrastructure.script` with one added line, in one shared part file. Only the first smoke writes a checkpoint and an export, under `/storage_nvme_3/mstefaniak/gdn2_smoke/`.

   Tests, in `tests/test_gdn2_configs.py`:
   - every file composes from its own directory, passes `src.definitions.validate` and `check_point` (what `run_exp.py` runs on every grid point), and instantiates on the meta device;
   - active parameters equal the exact totals above, are within 0.3% of dense, and neither `dff - 32` nor `dff + 32` is closer;
   - the h20 numbers and the 1:1 layouts hold too, built from `dense_h20` and `dense_h{H}` by overrides;
   - training FLOPs per token equal the table above;
   - a 4-GPU twin and a smoke differ from their recipe only in the keys their header lists.

   If a measured count differs from this file's tables, the layer or the formula is wrong: find which, fix it, and correct the table here.
7. **The whole model on the CPU.**
   - An export of a tiny `gdn2` model round-trips: same keys, bitwise tensors, bitwise fp32 logits.
   - A run killed between checkpoints and continued gives the uninterrupted run's losses and weights bitwise, as the existing end-to-end continuation test does for dense. Add the `gdn2` case to the existing parametrized tests where they take an attention type; otherwise one new test each.
   - `tiny_local` with `common.attention.type=gdn2` trains 12 steps and writes its checkpoint (slow).
8. **GPU tests,** marked `gpu`, in `tests/test_gdn2.py`. They fail, not skip, when fla is missing. Run them on one entropy H100 from a copy of the branch (`git archive <commit> | ssh entropy …`), in the pixi environment with `PYTHONPATH=$HOME/gdn2_tools/pylib`.
   - fla's `naive_recurrent_gdn2` equals our reference to a 1e-5 ratio in fp32. This checks our transcription against an independent one.
   - Kernel against reference at function level, fp32: output and all six gradients below 0.005, at the three probe shapes.
   - Kernel against reference at layer level with the same weights: fp32 output and every parameter's gradient below 0.005; under bf16 autocast the output below 0.02, and the measured ratio recorded.
   - `block.compile()` on a `gdn2` block: forward and backward equal eager within 0.005, and a 4-block stack takes 3 optimizer steps without a recompile after the first. Follow `test_on_cuda_every_gate_trains_under_compile_blocks_full`.
   - Each of the three layouts trains 5 steps under bf16 autocast and compile: every loss and gradient finite.
   - Two runs from one seed: the largest loss difference over 5 steps is recorded and below 1e-3.

   Also run the whole `pytest -m gpu` once. A failure outside the new file is checked against the same test on `ame_main` before it is called a regression.
9. **Training smokes on entropy,** submitted with `run_exp.py` from the worktree, one after another. For each, fill in a row of table D from its slurm log.
   - Pass: exit 0; every logged loss finite; the mean train loss of the last 10 steps is at least 1.0 below the mean of the first 10 (0.5 for the 60-step smokes); no CUDA error.
   - Record: seconds per step (median after step 20), MFU, peak GPU memory, the time to the first step, and the number of recompile warnings.
   - If micro-batch 32 runs out of memory at h12, halve it (accumulation 32), say so in the table, and put the same value in the recipe.
   - First smoke only: `scripts/eval_holdout.py --export <dir>` reproduces the run's `final_ce` within 1e-3.
   - Next to the pure h12 smoke's losses, write the standard dense h12 run's train loss at the same steps (the run is named in `documents/notes/standard_baselines_report.md`). This is context, not a pass condition: the schedules differ after warmup.
10. **Gate, then documents.**
    - Run the CPU gate, the slow CPU tests and `black --check`, and compare with step 1.
    - Update this file: the status, the records, the four tables, anything that departs from the plan.
    - `documents/concepts/attention-switching.md`: `gdn2` as a real type, its options, the two paths. `documents/README.md` already lists this file.
    - Commit the documents on `ame_main` with `(branch gdn2_baseline)` in the subject, then cherry-pick onto the branch.
    - Report: what was built, test counts before and after, the commits, the four tables, what is open.

### Records

One entry per step: date, commit, what was measured, what departed from the plan.

**Step 1, 2026-12-15.** Set-up, baseline, and trials of the kernel on two other GPUs.

- Branch `gdn2_baseline` and its worktree start at `c6b8fd10`. The baseline on the untouched tree is in table B. The CPU gate and `black` ran on the laptop, the slow tests on a100a's idle CPUs (job 53914, no GPU). On the laptop, with another session's test suite beside them, 34 of the 36 slow tests passed and two 4-process ones (`four_ranks_fsdp2` and `four_ranks_fsdp2_v5_gate` in `tests/test_continuation_e2e.py`) hit their own 900 s limit. Step 10 repeats each suite on the same machine.
- `scripts/gdn2_pylib.sh` builds the kernel folder from the two pinned wheels; it refuses a wrong hash and an existing folder. `~/gdn2_tools/pylib` is on the laptop and on entropy.
- **The import needs a GPU driver, not `transformers`.** On the CPU-only laptop `import fla.ops.gdn2` fails with `RuntimeError: 0 active drivers ([]). There should only be one.`, because Triton 3.3.1's `autotune` asks for the driver while it decorates a kernel (`triton/runtime/autotuner.py:130`). On a GPU node it works with `transformers` blocked. So fla is imported at the first CUDA forward, as planned, and the error for `backend: kernel` on the CPU must come before any fla import.
- **Trials on two other GPUs,** because every H100 was taken. They are not the gate. The A100 (job 53809) and the RTX 4090 (jobs 53916 and 53918) gave the same ratios to within 0.00001. On both, every comparison passed (on the 4090 after the memory fix below), two identical calls were bitwise equal, and autocast gave the same bf16 ratios:

  | Shape | fp32: output / largest gradient ratio | bf16: output / largest gradient ratio |
  |---|---|---|
  | `[2, 2048, 6, 128]` | 0.0011 / 0.0023 | 0.0034 / 0.0045 |
  | `[1, 200, 2, 128]` | 0.0012 / 0.0023 | 0.0034 / 0.0044 |
  | `[2, 64, 2, 32]` | 0.0011 / 0.0022 | 0.0033 / 0.0043 |

  | Training shape | First call (s): A100 / 4090 | Forward + backward (ms): A100 / 4090 | Peak memory (GB) |
  |---|---|---|---|
  | `[32, 2048, 6, 128]` (h12) | 203 / 227 | 21.9 / 21.1 | 4.43 |
  | the same, its compiled kernels on disk | not run / 30 | not run / 21.1 | 4.43 |
  | `[32, 2048, 8, 128]` (h16) | 193 / 213 | 28.6 / 27.8 | 5.91 |
  | `[16, 2048, 10, 128]` (h20) | 191 / 207 | 18.5 / 18.2 | 3.69 |

- **The start-up cost is compiling, not tuning.** A new process needs about 200 s for its first call, because it compiles every variant of the kernel. A second h12 process that found the first one's compiled kernels needed 30 s; that part is the tuning, which Triton 3.3.1 repeats in every process. The first version of this record said the opposite. It took the h16 and h20 times for runs with compiled kernels on disk, but the number of heads is a compile-time constant in these kernels, so each size compiles its own.
- **The probe changed after the A100 trial.** Its comparisons had taken 27 of the 38 minutes, compiling for six combinations of shape and dtype one after another. They now run first and at the same time, a process each: 6.5 minutes on the 4090, so the verdict no longer depends on the gate job's 40-minute limit. The first try ran out of memory in one process (job 53916), because the token loops kept theirs. They now free it, and the rerun (job 53918) peaked at 19.2 of the 4090's 24 GiB. An H100 has 80.
- GPU-hours used up to here: 1.05 of 8.

**Step 1, 2026-12-16: the gate failed** (entropy job 53808, one H100 of h100a, 6 min 17 s).

- The import works without `transformers`. The three fp32 comparisons passed, with the A100's ratios to within 0.00001, and two identical calls were bitwise equal. All three bf16 comparisons and all four timing runs crashed with the same error, so there are no speed or memory numbers for this GPU. The log, shortened:

  ```
  {"kind": "compare_failed", "case": "[2, 2048, 6, 128] bfloat16", "exit": 1, "stderr": [...
    File ".../triton/runtime/autotuner.py", line 156, in kernel_call
    ...
    File ".../triton/backends/nvidia/compiler.py", line 341, in make_llir
      pm.run(mod)
  RuntimeError: PassManager::run failed
  {"kind": "gate", "passed": false, "results": {"import": true,
    "[2, 2048, 6, 128] float32": true, "[2, 2048, 6, 128] bfloat16": false,
    "[1, 200, 2, 128] float32": true, "[1, 200, 2, 128] bfloat16": false,
    "[2, 64, 2, 32] float32": true, "[2, 64, 2, 32] bfloat16": false, "timing": false}}
  GATE FAILED
  probe exit 1
  ```

- **The compiler's own message is not in that log,** because the probe kept only the last 15 lines of each error. Compiling needs no GPU, so it was repeated on the laptop: the same torch, Triton and fla, with a stand-in for the GPU driver that reports an H100. It fails at the same place, every time with

  ```
  LinearLayoutConversions.cpp:1155: ... chooseStMatrixLayoutLeadingOffset(MLIRContext *, RankedTensorType, int):
  Assertion `instrN >= numColsPerChunk && "Each chunk is filled in with a single warp"' failed.
  ```

- **What fails** is every 8-warp variant of `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` (9 of its 27 variants) and of `chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64` (4 of 12), both in `fla/ops/common/chunk_delta_h.py`, and nothing else. Triton's tuner skips a variant that needs too many resources, but not one that fails like this.

  | Compiled on the laptop for | Variants | Fail |
  |---|---|---|
  | H100, bf16, 6, 8 or 10 heads of 128 (h12, h16, h20) | 213 each | 13 each |
  | H100, bf16, 2 heads of 32 | 204 | 10 |
  | H100, fp32, 6 heads of 128 | 213 | 0 |
  | A100, bf16, 6 heads of 128 | 234 | 0 |
  | H100, bf16, 6 heads of 128, with `TRITON_OVERRIDE_ARCH=sm80` | 213 | 0 |

  The fp32 and A100 rows agree with the real GPUs, where both passed. This check shows that a variant compiles, not that its results are right.
- **Where it comes from.** fla 0.6.1 added these 8-warp variants; 0.5.1 to 0.6.0 had 2 and 4 warps in both kernels. Triton had the same assertion for bf16 with 8 warps on H100s before ([triton#5609](https://github.com/triton-lang/triton/issues/5609), closed in February 2025).
- **Upstream reports that touch this kernel,** read on 12-16. [fla#1404](https://github.com/fla-org/flash-linear-attention/pull/1404), open: after an extremely large decay, later decays in the same chunk come out wrong. The probe draws only small decays, so step 8 should add a case with large ones. [fla#2109](https://github.com/fla-org/flash-linear-attention/pull/2109), fixed after 0.6.1: one term of the decay's gradient is summed in bf16. [fla#2074](https://github.com/fla-org/flash-linear-attention/issues/2074), open: a user reports silently wrong fine-tuning with fla 0.6.1 on an H100, through the v1 kernel and with Triton 3.6.0; the one attempt to reproduce it, on another GPU, found nothing.
- **The options, and the choice.** fla tries the 213 variants and keeps the fastest of each kernel; one that fails like this stops the run. Maciej chose option 1 on 12-16, with option 2 as the fallback if the gate fails again:

  | # | Option | What was known | Price |
  |---|---|---|---|
  | 1 | **Keep fla 0.6.1 and Triton 3.3.1, leave out those 13 variants (chosen)** | The other 200 compile for an H100, at the h12, h16 and h20 head counts. fla 0.5.1 to 0.6.0 had no 8-warp variants in these two kernels. Not run on an H100 in bf16 yet | A few lines where our layer imports fla. They change which variants are tried, not what is computed |
  | 2 | Keep both, give the kernel fp32 inputs | Passed on the H100 in this job. Speed and memory there are not measured | Most of the kernel's tensors take twice the memory, and every call needs casts |
  | 3 | Keep both, compile as for an A100 (`TRITON_OVERRIDE_ARCH=sm80` in the job) | All 213 variants compile. Not run on an H100 | It applies to every Triton kernel in the process, `torch.compile`'s too. The H100's own matrix instructions go unused |
  | 4 | fla-core 0.6.0 | Only 2 and 4 warps in these two kernels. Whether all of it compiles was not checked | 0.6.1 reorganized the GDN-2 kernels and changed the shared ones, so every check starts again |
  | 5 | A newer Triton in its own environment | torch 2.7.1 requires exactly 3.3.1, so torch changes too. fla recommends 3.9.0, and refuses to run a related kernel on this GPU with 3.4.0 to 3.7.0 because its results are wrong. Not checked | GDN-2 would train on other software than the dense and AME runs it is compared with |
  | 6 | The recurrence in chunks, in plain PyTorch | Nothing written or measured | The most work, and probably a slower layer |

- GPU-hours used: 1.16 of 8.

**Step 1, 2026-12-16: the gate again, without those variants: passed** (entropy job 54020, one H100, 12 min 27 s).

- The probe takes the 8-warp variants of the two state kernels out of the tuner's list before the first call. The other 200 compile for an H100 on the laptop.
- Two additions. At the head counts of h12, h16 and h20 it compares every remaining variant with the token loop, not only the ones the tuner picked, because a training job may pick others. And it keeps the compiler's own message.
- Every comparison passed ([table A](#validation)), with the ratios of the A100 and the 4090. At each head count all 200 variants gave the same error, to within 0.000001, so it does not matter which ones the tuner picks. In fp32 the tuner itself skips 13 more, which need more memory or registers than this GPU has.
- The kernel is twice as fast here as on the A100: 11.2 ms against 21.9 for h12's forward and backward.
- The branch was brought up to date with `ame_main` (merge `a02e17cf`), which now scores every training on downstream tasks, and the test baseline is measured again on that commit.
- GPU-hours used: 1.37 of 8.

**Steps 2 to 7, 2026-12-16: the layer, its registry type, the configs and the CPU tests.**

| Step | Commit | What was built | What its tests show |
|---|---|---|---|
| 2 | `0ecdf52d` | `src/core/gdn2.py`: the reference loop, and the call to the kernel | The loop equals the state equation written out with matrices, to 1e-10 in fp64, output and gradients |
| 3 | `d4d76445` | The layer, `GatedDeltaNet2` | Its parameters are [the table's](#the-layer), and its output equals the equations computed by hand |
| 4, 5 | `9eb8ccb6` | The type `gdn2` with its options and schema field; its cost and optimizer groups | All three layouts train on the CPU. The FLOPs equal a count by hand |
| 6 | `3cf00f81` | `configs/gdn2/`: six recipes, three 4-GPU twins, five smokes | Every total and FLOP count of this file, exactly ([table C](#validation)) |
| 7 | `247edef8` | GDN-2 cases in the existing tests of the export, the downstream scorer and the continuation, and one training run of `tiny_local` | An export gives the same tensors and logits bitwise. A killed and continued run ends bitwise where an uninterrupted one does: pure GDN-2 on one process and on four, and the AME hybrid on four |

- The tests were tested: 27 deliberate mistakes in the code and configs, one at a time. They caught 26 at once, and the last one after a test was extended (the decay computed in bf16).
- Not in the plan, found on the way:
  - **A compiled GDN-2 block is five graphs, not two.** torch 2.7.1 cannot split a graph inside a nested call, so it splits each of the three functions around the kernel. A dense or an AME block is one graph. All GDN-2 blocks share the five, and nothing recompiles after the first step.
  - **On 4 GPUs the decay rates are rounded to bf16.** FSDP2 hands every layer its parameters in bf16, so `A_log` and `dt_bias` are too, which moves a decay rate by up to about 2%. Everything computed from them is fp32.
  - A stack-wide `qk_norm: false` or `shift: false` is an error on a stack with a GDN-2 layer too, not only `true`.
  - **The scorer that runs after a training now has a Triton cache of its own** (`eedb842c`), as the training has. It compiled nothing before GDN-2, because it runs AME on its reference path. With Triton's default under `$HOME`, GDN-2 runs that finish together would break each other's files.

**Step 8, 2026-12-16: the GPU tests all pass.**

- `pytest -m gpu tests/test_gdn2.py` on one H100 of entropy, commit `eedb842c`: `13 passed, 58 deselected, 1 warning in 590.89s (0:09:50)` (job 54039).
- The whole GPU suite on two H100s, commit `502c8965`: `57 passed, 1142 deselected, 1 warning in 776.62s (0:12:56)` (job 54058). 16 of the 57 are GDN-2's. Three of those came after the first job: two check that the kernel never looks ahead, one trains the 4-GPU configs on two GPUs.

| Compared | Output or loss | Largest gradient | Bound |
|---|---|---|---|
| Our reference loop with fla's own, fp32 | 0.0000001 | 0.0000002 | 0.00001 |
| The kernel with the loop, fp32, at three shapes | 0.0012 | 0.0024 | 0.005 |
| The same, decays from 0.001 to 100 per token | 0.0012 | 0.0023 | 0.005 |
| A whole layer through the kernel and through the loop, fp32 | 0.0012 | 0.0032 | 0.005 |
| The same under bf16 autocast | 0.0055 | 0.0074 | 0.02 |
| Four compiled blocks with the same blocks uncompiled, fp32 | 0.0000001 | 0.0003 | 0.005 |
| Two training runs from one seed, 5 steps | 0 | — | 0.001 |
| The 4-GPU configs on two GPUs with their 1-GPU recipes on one, shrunk to h4, 4 steps | 0.006 | — | 0.05 |

Ratios as in table A; the last two rows are the largest difference in loss. The three layouts also train compiled in bf16, with no recompile after the first step. Inputs that differ from token t on give the same outputs before t, bit for bit, for t inside the kernel's 64-token chunks and at their edges.

- **Large decays are safe.** The kernel keeps this accuracy up to decays of about 10,000 per token. At 100,000 the largest error is 1%, at 1,000,000 it is 7% ([fla#1404](https://github.com/fla-org/flash-linear-attention/pull/1404)). The layer starts at 1.6 per token or less.
- **A GDN-2 layer takes three times as long as a dense one at 2048 tokens.** One h12 layer, forward and backward at the training shape `[32, 2048, 768]`, compiled, bf16: 19.5 ms, against 6.3 ms for dense v3's. fla's kernel alone takes 12.0 ms of it.
- **Departure from the plan: the three convolutions are computed as sums of shifted products,** not by `nn.Conv1d`, with the same weights and the same result (to 0.0000002 in fp32). The GPU's depthwise convolution took 6.9 ms of the layer, the sums take 3.1 ms. The whole layer went from 22.6 to 19.5 ms (jobs 54029 and 54035).

**Step 9, 2026-12-16 and 12-17: all five training smokes passed** ([table D](#validation)). The three on one H100 ran on 12-16. The two on four H100s waited in entropy's queue and ran on 12-17 (jobs 54061 and 54062, 10 minutes each).

- **The trained model cannot see the future, and the kernel computes what the loop computes.** Pure GDN-2 learned so much faster than dense that this was checked on the first smoke's export, on held-out rows (job 54059). With every token from some position on replaced, no earlier logit changed, bit for bit, at seven positions. With all 12 layers on the token loop instead of the kernel the loss of 8 rows is 4.68013, against 4.68007. And `scripts/eval_holdout.py` gives exactly the run's `final_ce`.
- **Mean train loss over the same steps.** All five use learning rate 2^-8 and the same 38 warmup steps. After those the smokes lower the rate to a tenth by step 150, and the two standard runs stay near its peak, so the last rows favour the smokes.

  | Steps | dense (`m8iemgcw`) | AME (`b4jgmwco`, v4) | pure GDN-2 | GDN-2 + dense | GDN-2 + AME |
  |---|---|---|---|---|---|
  | 10–19 | 7.453 | 7.384 | 7.106 | 7.700 | 7.034 |
  | 30–39 | 6.800 | 6.572 | 6.381 | 6.866 | 6.066 |
  | 50–59 | 6.466 | 6.037 | 5.722 | 6.400 | 5.556 |
  | 90–99 | 6.006 | 5.344 | 4.997 | 5.731 | 4.963 |
  | 140–149 | 5.594 | 4.856 | 4.653 | 5.291 | 4.597 |

  Dense attention starts slowly here, alone and inside the hybrid. This says nothing about the end of a run: AME leads dense by 0.7 at step 150 and ends 0.07 behind it.
- **Speed, against the standard runs on the same GPUs** (entropy's h100a, the same micro-batch and `compile_blocks_full`; their median step after step 20, from W&B). The first version of this record compared with LEM's dense step, 3.39 s, which is slower than entropy's, and said 1.6 times.

  | | h12, one H100: s/step | MFU | Peak GiB | h16, four H100s: s/step | MFU | Peak GiB per GPU |
  |---|---|---|---|---|---|---|
  | dense: `p15ixjnf`; at h16 `ykvdysy0`, `aomp869g`, `u2ps18mb` | 3.09 | 37.5% | 51.6 | 1.44 | 40 to 41% | 35.7 |
  | AME v2: `4fknyjba` | 3.35 (1.08×) | 33.4% | 69.3 | | | |
  | pure GDN-2 | 5.32 (1.72×) | 17.8% | 59.2 | 2.45 (1.70×) | 20.2% | 41.6 |
  | GDN-2 + dense 3:1 | 4.77 (1.54×) | 21.0% | 57.2 | | | |
  | GDN-2 + AME 3:1 | 4.91 (1.59×) | 20.3% | 62.5 | 2.30 (1.60×) | 22.4% | 42.8 |

  The dense h12 run is recipe v2; its logged config differs from v3's only in whether the evaluation batches are shuffled. Pure GDN-2 needs 18.5% (h12) and 16.2% (h16) fewer FLOPs than dense and still takes 1.7 times as long, because at 2048 tokens fla's kernel alone takes longer than a whole dense attention layer (12.0 against 6.3 ms, step 8).
- **Start-up.** Six to seven minutes to the first step: 3.5 to 4 for the model and the dataset, which every run needs, and 2.5 for compiling.
- **Recompiles.** One or two while the first step compiles, 8 to 11 at the first evaluation, which runs without gradients. None in any later step.
- The first smoke's scores on the downstream tasks are near chance, as they should be after 150 steps. The scoring took 10 min 14 s.
- The first step adds almost nothing through a GDN-2 layer: an update of norm 0.01 to a residual stream of norm 43, where the feed-forward adds 11. That is the paper's init, which is small twice in the output gate, and not a mistake.
- The recipes now take their checkpoint interval and time limit from these speeds (`0642aac2`). For h16 they were estimates from h12's, and the smokes on four H100s confirm them (next item).
- **h16 on four H100s, 60 steps each.** A step takes 2.45 s for pure GDN-2 (MFU 20.2%) and 2.30 s with AME 3:1 (22.4%), against the recipes' estimates of 2.6 and 2.4 s. So the 4-GPU recipes write a checkpoint every 57 to 58 minutes and would finish a run in about 5.5 of their 10 hours, and the 1-GPU recipes' estimate of about 10 s per step agrees with four times the measured step. Each GPU peaked at 42 to 43 GiB, and the four ranks logged the same losses. The compiler recompiled as at h12: once or twice in the first step, 8 and 11 times at the final evaluation (their first), never in between.
- GPU-hours used: 4.8 of 8, 1.3 of them for the two smokes on four H100s.

**Step 10, 2026-12-16 and 12-18: the gate and the documents.** The CPU gate, the slow tests and `black` on the final code are in table B. This file, `documents/README.md` and `documents/concepts/attention-switching.md` were committed on `ame_main` (`fd004254`, and the update of 12-18) and cherry-picked onto the branch. Afterwards the h12 smoke's checkpoint and export on h100a's local disk (2.8 GB) and the test checkouts on entropy were deleted. The kernel folder `~/gdn2_tools/pylib` stays, because the runs need it.

### Validation

**A. The kernel on an entropy H100 (step 1): gate passed.** Job 54020, 2026-12-16: torch 2.7.1+cu128, Triton 3.3.1, fla-core 0.6.1 without the 8-warp variants of its two state kernels; NVIDIA H100 80GB HBM3, driver 595.112.07. The first try, with them, is in the [records](#records).

| Shape `[B, T, heads, dim]` | dtype | Output ratio | Largest gradient ratio | The same, over all 200 variants | Pass |
|---|---|---|---|---|---|
| `[2, 2048, 6, 128]` (h12's heads) | fp32 | 0.0011 | 0.0023 | 0.0023 | yes |
| `[2, 2048, 6, 128]` | bf16 | 0.0034 | 0.0045 | 0.0045 | yes |
| the same, under bf16 autocast | bf16 | 0.0034 | 0.0045 | — | yes |
| `[2, 2048, 8, 128]` (h16's) | bf16 | 0.0034 | 0.0045 | 0.0045 | yes |
| `[2, 2048, 10, 128]` (h20's) | bf16 | 0.0034 | 0.0045 | 0.0045 | yes |
| `[1, 200, 2, 128]` | fp32 | 0.0012 | 0.0023 | — | yes |
| `[1, 200, 2, 128]` | bf16 | 0.0034 | 0.0044 | — | yes |
| `[2, 64, 2, 32]` | fp32 | 0.0011 | 0.0022 | — | yes |
| `[2, 64, 2, 32]` | bf16 | 0.0033 | 0.0043 | — | yes |

| Training shape, bf16 | First call (s) | Forward + backward (ms) | Peak memory (GB) | Two calls bitwise equal |
|---|---|---|---|---|
| `[32, 2048, 6, 128]` (h12) | 130 | 11.2 | 4.43 | yes |
| the same, its compiled kernels on disk | 27 | 11.4 | 4.43 | yes |
| `[32, 2048, 8, 128]` (h16) | 121 | 14.5 | 5.91 | yes |
| `[16, 2048, 10, 128]` (h20) | 118 | 9.7 | 3.69 | yes |

**B. Tests.**

| Suite | Baseline (before step 2) | Final (step 10) |
|---|---|---|
| CPU gate: passed / skipped / failed | 983 / 0 / 0 | 1101 / 0 / 0 (`0642aac2`) |
| Slow CPU tests: passed / skipped / failed | 36 / 0 / 0 | 40 / 0 / 0 (`eedb842c`) |
| `black --check` | clean, 97 files | clean, 100 files (`0642aac2`) |
| `pytest -m gpu tests/test_gdn2.py` | — | 16 / 0 / 0 in job 54058 on two H100s; 13 / 0 / 0 in job 54039 on one, before the last three were added |
| `pytest -m gpu`, whole suite | — | 57 / 0 / 0 (job 54058, two H100s) |

The baseline is `a02e17cf`, the branch after it was brought up to date with `ame_main`: the CPU gate in 25 min 26 s on the laptop, the slow tests in 49 min 25 s on a100a (job 54022). On `c6b8fd10`, where the branch started, it was 929 and 36. The final slow tests took 58 min 49 s on a100a (job 54041). The commits after `eedb842c` change only `configs/gdn2`, its tests and the GPU tests, so they were not run again.

**C. Matching, measured on the real layer (step 6).**

| Config | `dff` | Active parameters | Against dense | Training FLOPs per token (against dense) |
|---|---|---|---|---|
| `gdn2_h12` | 2144 | 183,880,008 | +0.232% | 892,477,440 (−18.5%) |
| `gdn2_dense31_h12` | 2368 | 183,552,546 | +0.053% | 941,856,768 (−14.0%) |
| `gdn2_ame31_h12` | 2368 | 183,561,834 | +0.058% | 941,884,416 (−14.0%) |
| `gdn2_h16` | 2912 | 355,470,464 | +0.213% | 1,861,091,328 (−16.2%) |
| `gdn2_dense31_h16` | 3200 | 354,888,480 | +0.049% | 1,948,876,800 (−12.3%) |
| `gdn2_ame31_h16` | 3200 | 354,904,992 | +0.053% | 1,948,925,952 (−12.3%) |

**D. Training smokes on entropy (step 9).**

| Smoke | Job | Loss, first 10 / last 10 steps | s/step | MFU | Peak memory (GiB) | First step after (s) | Recompiles after the first step | Pass |
|---|---|---|---|---|---|---|---|---|
| `smoke_gdn2_h12_entropy` | 54040 | 9.03 / 4.65 | 5.32 | 17.8% | 59.2 | 416 | 0 | yes |
| `smoke_gdn2_dense31_h12_entropy` | 54047 | 8.84 / 5.29 | 4.77 | 21.0% | 57.2 | 366 | 0 | yes |
| `smoke_gdn2_ame31_h12_entropy` | 54057 | 8.83 / 4.60 | 4.91 | 20.3% | 62.5 | 372 | 0 | yes |
| `smoke_gdn2_h16_4gpu_entropy` | 54061 | 9.05 / 6.49 | 2.45 | 20.2% | 41.6 | 402 | 0 | yes |
| `smoke_gdn2_ame31_h16_4gpu_entropy` | 54062 | 9.09 / 6.62 | 2.30 | 22.4% | 42.8 | 420 | 0 | yes |

The h12 smokes run 150 steps on one H100, the h16 ones 60 steps on four, where the peak memory is per GPU. `final_ce` of the first smoke: logged 4.62890625, from the export 4.62890625 (job 54059). Of the other two h12 smokes: 5.2500 with dense, 4.5742 with AME. Of the h16 smokes: 6.4004 pure, 6.5273 with AME.

## After this plan

Each item needs Maciej's go.

1. **Declare the kernel in the environment.** `fla-core == 0.6.1` and `einops == 0.8.2` in `pixi.toml`, and the two wheels added to `pixi.lock` by hand for the three platforms, so the lock stays at v6 and nothing is re-solved. Then `scripts/sync_cluster_env.sh <PIXI_HOME> --apply` on each cluster that will run GDN-2, and the `PYTHONPATH` line leaves the configs. This changes his cluster environments.
2. **The runs.** The LR grid at h12 for the three layouts (n = 7, 8, 9, one step further when the best is on an edge), then h16. Which cluster, and whether the partners are rerun there: today dense h12's best (2^-7) is on LEM, gated AME's (2^-8) on entropy, and the standard AME v5 runs have not run. The h12 grid is nine runs of 5 to 6 hours on one GPU, about 50 GPU-hours; one h16 run takes about 5.5 hours on four H100s at the smokes' speed, or about 21 on one (estimated). Each start compiles for about 2.5 minutes, on every GPU of the job. Compiled kernels kept between jobs would save most of that, but they have to be copied into each rank's own folder first, because ranks that share one race (`isolate_triton_cache`).
3. **The cost model.** GDN-2 rows in `documents/concepts/ame-model.md` and `documents/scripts/h_balanced_flops.ipynb`: decode cost per token is flat in context length.
4. **The evaluation phases** of `ame_inference_plan.md` (loss by token frequency and position, long context) on GDN-2 exports.
5. **Raise pure GDN-2's MFU** by [route A](#raising-pure-gdn-2s-mfu): four changes in `gdn2.py`, the GPU tests and one smoke. Done before the runs, it makes the h12 grid about 10% cheaper.

## Raising pure GDN-2's MFU

**Status (2026-12-19): measured on one LEM H100. Nothing in `src/` has changed yet.**
- **Code only (route A):** four changes to `gdn2.py` on today's stack would take pure GDN-2 from 17.8% to 19.8% MFU at h12, and from 20.2% to 22.4% at h16.
- **Newest stack (route D):** the newest torch, Triton and fla, with the same changes and fla's Gluon convolution, would reach 21.5% and 24.2%.
- **JAX kernel swap (route E):** jax-linear-attention's kernel in place of fla's, with nothing else changed, would reach 21.7% and 24.2%.

The kernel is the lever. fla's kernel takes 12.7 ms of the layer's 22.1 ms, while jax-linear-attention computes the same function in 7.4 ms. Maciej, 12-19: "below 20% MFU is quite low"; test every option, precisely, on LEM.

### Routes

Each MFU is projected onto the smokes' measured steps (5.32 s at h12 on one H100, 2.45 s at h16 on four), using the measured change per layer call.
- "Layer" is the compiled GDN-2 layer, forward and backward, at h12 (h16 after the slash), timed on the same GPU as today's.
- 1.000 is today's layer: 22.1 ms on LEM's H100, where dense v3's layer takes 6.5 ms.

| | Route | Layer vs today | MFU h12 / h16 | What it takes |
|---|---|---|---|---|
| 0 | today: torch 2.7.1, Triton 3.3.1, fla 0.6.1 | 1.000 | 17.8 / 20.2% | – |
| **A** | **today's stack, four changes in `gdn2.py`**: (1) fla keeps its forward tensors (`disable_recompute`); (2) fla computes the decay from W_f2 W_f1 x itself (`gate_in`); (3) every projection of x as one matmul (`fused_in`); (4) fla's fused RMSNorm and output gate (`normgate`) | **0.855 / 0.855** | **19.8 / 22.4%** | +7.9 GiB per GPU at h12 and +7.0 at h16 (the smokes peaked at 59.2 and 41.6 GiB on 80 GB cards); the GPU tests and one smoke |
| B | the newest stack (torch 2.16, Triton 3.9, fla 0.6.2), nothing else | 0.926 / 0.929 | 18.8 / 21.2% | a new environment for the whole repo |
| C | B + A + `l2out`, `fused_qkv`, `max-autotune` (each pays only on B) | 0.832 / – | 20.2% / – | B |
| D | C + fla's Gluon convolution | 0.755 / 0.764 | 21.5 / 24.2% | B, plus running Gluon despite fla's refusal under `torch.distributed`, which nano always initializes (not tried under torchrun) |
| E | jax-linear-attention's kernel in place of fla's, nothing else | kernel only: 0.582 / 0.598 | 21.7 / 24.2% | the JAX kernel inside a torch step (DLPack), or a port to Triton; neither tried |

A's set was timed together with two changes that add nothing: causal-conv1d's convolution (`mix`) and `max-autotune`. Taking either out moves it by +0.08 and −0.06 ms.

**Recommendation: route A now.** It needs no environment change and gains 2.0 points at h12 and 2.2 at h16.
- B to D need the whole repo on torch 2.16 and buy at most 1.7 more points at h12.
- E alone gains as much as D and touches only the kernel call. With A's two changes outside the kernel (`fused_in`, `normgate`), it would give roughly 22.5% at h12 and 25% at h16 (an estimate, not measured together).
- Against dense on the same stack, D reaches 0.57 of dense's MFU at h12 and 0.59 at h16, close to jax-linear-attention's 0.60. Most of the gap to its 33.7% is the dense baseline: its dense model runs at about 56% (33.7 / 0.60) at 1.3B, ours at 37.5% (h12) and about 41% (h16).

### Every option

All times are in ms, forward and backward, the median of 30 calls after an L2 flush, at h12 on one LEM H100.
- **Kernel:** fla's `chunk_gdn2` alone. Today: 12.70.
- **Layer, alone:** one change to today's layer. Today's stack (t27): 22.14. Newest stack (t216): 20.54.
- **Adds to the best set:** the best set without the change, minus the best set (t27 best 18.94, t216 best 16.75).
- The runs used three nodes, and each ratio is taken within one node. On today's path the nodes agree within 0.4%: kernel 12.70 and 12.75 ms, layer 22.14 and 22.19.

| Option | Kernel | Layer alone, t27 / t216 | Adds to the best set, t27 / t216 | Verdict |
|---|---|---|---|---|
| fla 0.6.2 instead of 0.6.1 | 12.66 | – | – | no gain |
| torch 2.16 + Triton 3.9 (fla 0.6.1) | 11.16; with fla 0.6.2, `l2out` and `disable_recompute`: 9.82 | – / 20.54 | – | B. Triton 3.9 compiles fla's two backward kernels faster: `dqkg` 4.13 → 3.60, `bwd_intra` 3.49 → 2.51 |
| `disable_recompute` | 11.88 | 21.37 / 19.76 | 0.93 / 0.94 | A |
| `use_gate_in_kernel` | 12.89 † | 21.69 / 20.11 | 0.46 / 0.61 | A |
| q and k normalized before the call (`l2out`) | 12.17; with `disable_recompute` 11.40 | 22.12 / 20.13 | not in the set / 0.56 | C |
| `state_v_first` | 12.72 | 22.23 / 20.71 | – | no gain |
| `safe_gate` (clamps g at −5: another function) | 11.04 | – | – | not usable |
| `FLA_USE_FAST_OPS=1` | 12.67; t216: 11.15 | – | – | no effect (without it on that GPU: t216 11.08) |
| `FLA_USE_TMA=1` | 12.71; t216: 11.10 | – | – | no effect |
| Triton 3.9 with all of fla's 8-warp variants / the two left out as today | 11.08 / 11.11 | – | – | no difference |
| every projection of x as one matmul (`fused_in`) | – | 20.94 / 19.32 | 0.61 / 0.06 | A |
| fla's `FusedRMSNormGated` (`normgate`) | – | 21.93 / 20.39 | 0.14 / 0.14 | A |
| q, k, v as one projection and one convolution (`fused_qkv`) | – | 25.42 / 20.43 | not in the set / 0.75 | C |
| `max-autotune-no-cudagraphs` | – | 21.54 / 20.18 | −0.06 / 0.20 | C |
| convolution: fla's Triton | – | 22.31 / 20.41 | – | no gain |
| convolution: causal-conv1d's CUDA kernels via fla (`cuda`, `mix`) | – | 21.61, 21.51 / – ‡ | 0.08 / – | not worth the package |
| convolution: fla's Gluon | – | – / 19.70 | – / 1.71 | D |
| convolution: `F.conv1d` | – | 27.11 / 23.57 | – | slower |
| the kernel call traced by the compiler | – | 22.15 / 20.53 | – | no gain |
| jax-linear-attention 0.2.0, normalization in the kernel | 7.39 (h16: 4.98) | – | – | E |
| cuDNN `gated_delta_net_v2` (frontend 1.35.1) | refused: "requires SM100 / SM103 / SM107 (found 90)" | – | – | Blackwell only |

† With `use_gate_in_kernel` the kernel computes the decay itself. The other kernel rows get g precomputed for free, so it looks slower alone; in the layer it is faster.
‡ causal-conv1d was installed only for today's stack, from its prebuilt wheel for torch 2.7.

Checks:
- Every kernel option set matches the token loop of `src/core/gdn2.py` in fp64, as closely as fla's own base set: 2.9e-3 for the fp32 inputs' gradients (`safe_gate`: 3.1e-3) and 3.8e-3 for the bf16 output.
- Every layer variant matches today's layer on the same input and weights: output, input gradient and weight gradients within 6.9e-3.
- jax-linear-attention's token loop matches ours to 1.4e-7 in fp64, and its kernel matches that loop to 3.6e-3 (worst gradient 5.7e-3).
- In the per-kernel profile, a change never moves a kernel it does not touch. `disable_recompute` halves the per-call time of the two forward kernels the backward reruns: `gdn2_fwd_wy` 0.98 → 0.53 and `gdr_fwd_h` 0.65 → 0.32.

### Where a step goes, and what others get

At h12 on one H100 (entropy), a pure GDN-2 step takes 5.32 s and a dense step 3.09 s. The step-8 profile, times the 192 layer calls per step:
- fla's kernel: 2.30 s (43% of the step), at about 1% MFU;
- the convolutions: 0.60 s (11%);
- the projections: 0.84 s (16%), at 35.5%;
- the rest: 1.58 s (30%), at 39.5%.

| Source | Model, one H100 | MFU | GDN-2 / dense, same stack |
|---|---|---|---|
| jax-linear-attention 0.2.0 (JAX, its own Pallas Mosaic GPU kernels) | pure GDN-2 1.3B | 33.7% bf16 | 0.60 |
| GDN-2 paper, Fig. 2 (its own Triton kernels) | 1:1 hybrid with 2K sliding-window attention, 1.3B | ~30% (my conversion of 38.0K tokens/s) | – |
| flame (fla's trainer), run by jax-linear-attention | KDA / GDN-1 / transformer, 1.3B | 22.0 / 25.3 / 48.9% | 0.45 / 0.52 / – |
| ours today | pure GDN-2, h12 / h16 | 17.8 / 20.2% | 0.47 / 0.50 |

Nobody publishes pure GDN-2 trained with PyTorch and fla. cuDNN's GDN-2 and Flash-GDN2 (arXiv 2612.14177) run on Blackwell only.

### Findings beyond the timings

- **fla's Gluon convolution never runs in training.** Its availability check returns False whenever `torch.distributed` is initialized, and `main.py`'s `distributed_setup()` initializes it even on one GPU. fla then falls back to its Triton convolution without a word. fla gives no reason (likely a blanket guard for context parallelism, which we do not use).
- **With Triton ≥ 3.4, fla writes its autotuning to disk** (`FLA_CACHE_RESULTS`, on by default). The key leaves out batch, length and heads, so a run whose Triton cache already holds a test's tuning reuses it. In the bench, tuning at the check case first made `dqkg` 4.5% slower on the same GPU (4.32 vs 4.13 ms), and the whole kernel 1.0% slower. Triton 3.3.1 (today's) tunes in memory only. On a newer stack, GDN-2 runs should set `FLA_CACHE_RESULTS=0`.
- **`disable_recompute` keeps six more tensors per layer.** w, u, q·g, k·g and v_new are [B, T, H, 128] in bf16, and the state h is [B, T/64, H, 128, 128]. That is 0.66 GiB per layer and micro-batch at h12: 7.9 GiB over 12 layers, and 7.0 GiB at h16 over 16 layers on four GPUs. nano has no activation checkpointing, so all of it stays until the backward.
- **LEM's H100 (94 GB, 700 W) is not entropy's (80 GB HBM3).** Today's h12 layer takes 22.1 ms on LEM's and 19.5 on entropy's (step 8); dense v3's takes 6.5 and 6.3. Every comparison here is therefore within one GPU, and projections use ratios. Entropy jobs 54488 and 54489, still queued, would repeat the kernel and layer benches on entropy's H100.
- **Noise:**
  - three fresh processes timed today's kernel within ±0.3%;
  - two rounds in one process: 12.70 and 12.70 ms;
  - no drift: today's kernel, timed again at the end of the 76-minute kernel job, took 12.75 ms, within 0.6% of the same GPU's earlier runs tuned the same way (12.67-12.71).

### Method

- **Timing:** each call is timed with CUDA events after an L2 flush, taking the median of 30 after warm-up. Every row is timed twice in one process.
- **Tuning:** fla's kernels are tuned at each shape, as a training process tunes at its first step, and every row records the config each tuned kernel ran with.
- **The best set:** every change faster alone by more than 0.5% and by twice today's p10-p90 spread, all together. At h12, the set is also timed without each change.
- **Projection:** the measured step plus calls × entropy's per-call time × (ratio − 1). At h12 that is 192 calls of 19.5 ms per layer (12.0 per kernel). At h16 it is 128 calls per GPU, scaled by the bench's own h16/h12 ratio.
- **Environments:**
  - today's: the nano pixi environment;
  - the newest: a scratch venv with torch 2.16.0+cu132 and Triton 3.9.0;
  - JAX: JAX 0.11.2 with jax-linear-attention 0.2.0;
  - fla 0.6.1 and 0.6.2 each in a hash-pinned folder.
- **Not tested:**
  - Flash-GDN2 (no code; B200);
  - fla's intra-card context parallelism (inference);
  - `FLA_TRIL_PRECISION` and the TileLang backend (not on GDN-2's path);
  - other chunk sizes (the kernel requires 64);
  - causal-conv1d on torch 2.16;
  - Gluon under torchrun;
  - the JAX kernel inside a torch step.
- **Jobs:**
  - LEM 6637792 (kernel), 6637793 (JAX, cuDNN, layers, cross-check) and 6637889 (the follow-up, after the scripts were changed to tune at each shape), on one H100 each: 2.4 H100-hours;
  - entropy dry runs 54486 (no GPU), 54487 and 54494 (RTX 4090): 0.8 GPU-hours.
- **Scripts:** `scripts/gdn2_bench_{kernel,layer,jax,cudnn,report}.py` on `gdn2_baseline`. `gdn2_bench_report.py <results folder>` prints every table above, with each row's projection.
- **Results:** `/lustre/pd03/plgrid/plgllmefficont3/nano/plgmstefaniak/gdn2_bench/`, in `results` (the first two jobs) and `results2` (the follow-up, whose numbers this section quotes for today's stack), each with its step list and logs.

## The goal command

```
/goal Execute the "Implementation plan" section of documents/notes/gdn2_baseline_plan.md in ~/code/nano, steps 1 to 10 in order. It builds the GDN-2 attention type (registry type gdn2) for the H-balanced model on a new branch gdn2_baseline in the worktree ~/code/nano-gdn2, with CPU tests, GPU tests and five short training smokes on entropy. Read the whole document first: its Decisions, layer definition, dff tables and Rules are binding, and its numbers are what the tests must reproduce.

Step 1 ends in a gate: the fla-core 0.6.1 kernel must match the reference recurrence on an entropy H100 with our torch 2.7.1 and Triton 3.3.1. If the gate fails, write the record and the options into the document, report, and do nothing after step 1.

Limits:
- Never change the session's working directory; reach the worktree by absolute path and git -C.
- Push nothing to origin (the cemetery snapshot run_exp.py pushes is fine). Do not merge into ame_main; ame_main gets doc commits only, staging only your own hunks.
- Do not edit pixi.toml, pixi.lock, any cluster PIXI_HOME or configs/_cluster/*. The kernel comes from ~/gdn2_tools/pylib on PYTHONPATH.
- GPU work on entropy only, as mstefaniak, with sbatch: at most 8 GPU-hours in all and 4 GPUs per job. Only the probe, the GPU tests and the five smokes: no LR grid, no full training run.
- Smokes log to stdout. A W&B key, if ever needed, goes on stdin only.
- Copy no code from NVIDIA's GatedDeltaNet-2 repository, and none from fla into the repo.
- Existing dense and AME configs must build the same models as today; do not loosen an existing test.
- If the code contradicts the plan, or a number differs from the document's tables and you cannot find why, stop and ask Maciej.

Done when one of these holds, and the final report shows it:
(a) Step 1's gate failed: the record, the failing output and the options are in the document, committed on ame_main, and the report quotes them.
(b) All of:
- the CPU gate has 0 failed and 0 errors with no more skips than the step-1 baseline, the slow CPU tests have 0 failed, and black --check is clean; the report quotes the pytest summary lines before and after;
- pytest -m gpu tests/test_gdn2.py on an entropy H100 has 0 failed; the report quotes its summary line and job id;
- the five smokes ran, and tables A to D of the document are filled in, a failed smoke with its log lines;
- the document's status says what was built at which commit of gdn2_baseline, and that update is committed on ame_main and cherry-picked onto gdn2_baseline;
- git status and git log show nothing pushed, and pixi.toml and pixi.lock unchanged.

End every turn that leaves a job running with a line starting "WAITING" that names the job and the wake trigger, and the last turn with a line starting "DONE".
```
