# Full trainings of the dense and AME models: the current held-out set

**Status: complete for 2026-11-27 → 2026-12-16: 64 runs, 62 trained to their last step and 2 stopped early.** Generated from W&B on 2026-12-18 by [full_training_runs.py](../scripts/full_training_runs.py), which stops on any full-length run it cannot place: to add new runs, list them there and run it again.

- **What is here:** every run in W&B `ideas_cv/nano-ame` and `ideas_cv/nano-ame-parity` configured for its size's whole token budget, at batch 512 × 2,048 tokens: h12 3,815 steps (4B tokens), h16 7,630 (8B), h20 15,259 (16B). Every run here is scored on the current held-out set: the end of each of FineWeb's 64 equal segments (PR #200, on `ame_main` since 2026-11-27). All have seed 123.
- **The runs before 2026-11-27** are in [full_training_runs_old.md](full_training_runs_old.md). They were scored on the old held-out set, where the same model's `final_ce` reads 0.12–0.13 lower: compare them with these by train loss, never by `final_ce`.
- **What is not:** any run configured for fewer steps (smoke and short tests), the MFU benchmarks (`nano-mfu-audit`), and `llm-random-test`, which holds other people's runs (e.g. Janek's `h16_chinchilla`, at sequence length 1,024) and test runs.
- **Columns:** LR is 2⁻ⁿ, with AME's banks in brackets when they train faster. *Where* is the cluster and GPU count; *Start* the day the run began (CET, 2026); *Hours* the W&B runtime. `final_ce` is the held-out loss at the end, rounded through bf16: ±0.008 a run.
- **The gaps in the outcomes** are the records' paired gaps: the mean train-loss difference over the last 500 steps of two runs that pair ([comparing-runs.md](../concepts/comparing-runs.md)). They can differ from the tables' `final_ce` differences by 0.01–0.02. Within 0.022 is a tie (AME h12's band; dense has none measured).

## Experiments

| # | Experiment | Models | Sizes | Dates | Runs | Outcome |
|---:|---|---|---|---|---|---|
| 1 | [Standard baselines: AME v4 against dense v3](#e1) | dense, AME | h12, h16, h20 | 11-27 → 11-30 | 11 | AME v4 trails dense: +0.070, +0.032, +0.047; 1 GPU ties 4 |
| 2 | [Attention gates A: the screen at h12](#e2) | AME | h12 | 11-27 → 11-28 | 9 | `Aelem_sig` the only win (−0.029) |
| 3 | [Attention gates B: the screen at h16](#e3) | AME | h16 | 11-28 → 11-29 | 9 | `Aelem_sig` wins again (−0.035) and becomes AME v5 |
| 4 | [Attention gates C: the blown-up arms one LR step lower](#e4) | AME | h12, h16 | 11-30 | 5 | No blow-ups at 2⁻⁹, and no gains |
| 5 | [Attention gates D: the LR of the gated AME](#e5) | AME | h12, h16 | 12-03 → 12-04 | 2 + 2 stopped | Gated AME keeps 2⁻⁸ |
| 6 | [Attention gates E: the same gate on dense](#e6) | dense | h12, h16 | 12-02 → 12-04 | 10 | The gate ties on dense; not kept |
| 7 | [Attention gates F: ungated dense at the gated model's LRs](#e7) | dense | h12, h16 | 12-06 | 5 | Dense's best LR is 2⁻⁷ at h12 and h16 |
| 8 | [AME KV-cache variants: half of dense's cache](#e8) | AME | h12, h16 | 12-16 | 4 | Half the cache costs about 0.02; `gqka` no better than `gqa` |
| 9 | [AME bank width: the length of the query and key vectors](#e9) | AME | h12, h16 | 12-16 | 7 | 4× the width: −0.019 (h12), −0.023 (h16) for about 2× the time |

<a id="e1"></a>

## 1. Standard baselines: AME v4 against dense v3

- **Question:** AME against dense at every size, at the tuned LRs; and 1 GPU against 4.
- **Outcome:** AME trails dense at every size: +0.070 (h12), +0.032 (h16; +0.033 on 4 GPUs), +0.047 (h20, against the dense run that did not spike). 1 GPU against 4 ties in all four pairs, within 0.003. Dense h20 at 2⁻⁹ spiked early in 2 of its 3 runs.
- **Setup:** Dense v3: GQA with RoPE, QK-norm and the KV shift. AME v4: banks with ALiBi, the KV shift and a sink, σ = 1e-4 at 4× the LR, the feed-forward widened by dmodel/3 to match dense's active parameters.
- **Record:** [standard_baselines_report.md](standard_baselines_report.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`m8iemgcw`](https://wandb.ai/ideas_cv/nano-ame/runs/m8iemgcw) | `std_dense_h12_lr8_v3` | h12 dense | dense v3 | 2⁻⁸ | LEM, 1 GPU | 11-27 | 3.8 | 3.0664 | lm-eval scores in W&B |
| [`b4jgmwco`](https://wandb.ai/ideas_cv/nano-ame/runs/b4jgmwco) | `std_ame_h12_lr8_v4` | h12 AME | AME v4, `dff` 3328 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 11-27 | 4.3 | 3.1445 | lm-eval scores in W&B |
| [`l8anei0x`](https://wandb.ai/ideas_cv/nano-ame/runs/l8anei0x) | `std_dense_h16_lr9_v3` | h16 dense | dense v3 | 2⁻⁹ | LEM, 1 GPU | 11-28 | 13.6 | 2.8467 | lm-eval scores in W&B |
| [`euohd18e`](https://wandb.ai/ideas_cv/nano-ame/runs/euohd18e) | `std_dense_h16_lr9_v3_4gpu` | h16 dense | dense v3, 4-GPU twin | 2⁻⁹ | LEM, 4 GPUs | 11-28 | 3.4 | 2.8428 | lm-eval scores in W&B |
| [`epfihxym`](https://wandb.ai/ideas_cv/nano-ame/runs/epfihxym) | `std_ame_h16_lr8_v4` | h16 AME | AME v4, `dff` 4448 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 11-28 | 15.3 | 2.8857 | lm-eval scores in W&B |
| [`8etlkkts`](https://wandb.ai/ideas_cv/nano-ame/runs/8etlkkts) | `std_ame_h16_lr8_v4_4gpu` | h16 AME | AME v4, `dff` 4448, 4-GPU twin | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 11-27 | 4.2 | 2.8848 | lm-eval scores in W&B |
| [`98hxvvhv`](https://wandb.ai/ideas_cv/nano-ame/runs/98hxvvhv) | `std_dense_h20_lr9_v3` | h20 dense | dense v3 | 2⁻⁹ | LEM, 1 GPU | 11-28 | 62.1 | 2.6553 | spiked at step 153, one step after the LR peak; lm-eval scores in W&B |
| [`epkgui9l`](https://wandb.ai/ideas_cv/nano-ame/runs/epkgui9l) | `std_dense_h20_lr9_v3_4gpu` | h20 dense | dense v3, 4-GPU twin | 2⁻⁹ | LEM, 4 GPUs | 11-28 | 11.3 | 2.6406 | lm-eval scores in W&B |
| [`8b4qlmnr`](https://wandb.ai/ideas_cv/nano-ame/runs/8b4qlmnr) | `std_dense_h20_lr9_v3_4gpu` | h20 dense | dense v3, 4-GPU twin, rerun | 2⁻⁹ | LEM, 4 GPUs | 11-30 | 18.8 | 2.6533 | spiked at steps 145–158; lm-eval scores in W&B |
| [`na8p88rh`](https://wandb.ai/ideas_cv/nano-ame/runs/na8p88rh) | `std_ame_h20_lr8_v4` | h20 AME | AME v4, `dff` 5536 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 11-28 | 65.7 | 2.6914 | lm-eval scores in W&B |
| [`vmoh0pel`](https://wandb.ai/ideas_cv/nano-ame/runs/vmoh0pel) | `std_ame_h20_lr8_v4_4gpu` | h20 AME | AME v4, `dff` 5536, 4-GPU twin | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 11-28 | 13.7 | 2.6934 | lm-eval scores in W&B |

<a id="e2"></a>

## 2. Attention gates A: the screen at h12

- **Question:** Which gate helps AME: A on the heads' read before `W_O` (headwise or elementwise), B on the attention output, or both; sigmoid or SiLU?
- **Outcome:** `Aelem_sig` is the only win (−0.029); four ties; three losses, each a blow-up (`Ahead_sig`, `Ahead_silu`, `B_silu`).
- **Setup:** `dff` re-matched so every arm keeps dense's active parameters.
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`pl7uweqs`](https://wandb.ai/ideas_cv/nano-ame/runs/pl7uweqs) | `gate_h12_control_lr8` | h12 AME | control: AME v4, `dff` 3328 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-27 | 3.9 | 3.1465 | the h12 screen's control |
| [`f61hxi18`](https://wandb.ai/ideas_cv/nano-ame/runs/f61hxi18) | `gate_h12_Aelem_sig_lr8` | h12 AME | AME v4 + `Aelem_sig`, `dff` 3072 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-27 | 4.0 | 3.1211 | AME v5 at h12; lm-eval scores in W&B |
| [`n3lhpvy5`](https://wandb.ai/ideas_cv/nano-ame/runs/n3lhpvy5) | `gate_h12_Aelem_silu_lr8` | h12 AME | AME v4 + `Aelem_silu`, `dff` 3072 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-28 | 4.0 | 3.1289 |  |
| [`to1rtqyu`](https://wandb.ai/ideas_cv/nano-ame/runs/to1rtqyu) | `gate_h12_Ahead_sig_lr8` | h12 AME | AME v4 + `Ahead_sig`, `dff` 3328 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-27 | 4.0 | 3.2197 | blew up, steps 442–650 |
| [`v1p7ci03`](https://wandb.ai/ideas_cv/nano-ame/runs/v1p7ci03) | `gate_h12_Ahead_silu_lr8` | h12 AME | AME v4 + `Ahead_silu`, `dff` 3328 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-27 | 4.0 | 3.1924 | blew up, steps 72–92 |
| [`r6f5azgc`](https://wandb.ai/ideas_cv/nano-ame/runs/r6f5azgc) | `gate_h12_B_sig_lr8` | h12 AME | AME v4 + `B_sig`, `dff` 3072 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-28 | 4.0 | 3.1543 |  |
| [`1dtc1vj0`](https://wandb.ai/ideas_cv/nano-ame/runs/1dtc1vj0) | `gate_h12_B_silu_lr8` | h12 AME | AME v4 + `B_silu`, `dff` 3072 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-28 | 4.0 | 3.2168 | blew up, steps 68–85 |
| [`5kjz5zlw`](https://wandb.ai/ideas_cv/nano-ame/runs/5kjz5zlw) | `gate_h12_AelemB_sig_lr8` | h12 AME | AME v4 + `AelemB_sig`, `dff` 2816 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-28 | 4.0 | 3.1299 |  |
| [`368693is`](https://wandb.ai/ideas_cv/nano-ame/runs/368693is) | `gate_h12_AelemB_silu_lr8` | h12 AME | AME v4 + `AelemB_silu`, `dff` 2816 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-28 | 4.0 | 3.1602 |  |

<a id="e3"></a>

## 3. Attention gates B: the screen at h16

- **Question:** The same nine arms at h16.
- **Outcome:** `Aelem_sig` (−0.035) and `AelemB_sig` (−0.027) win; four ties; both SiLU-on-B arms blew up. Maciej chose `Aelem_sig` on 2026-12-01: the standard AME since 2026-12-07 (recipe v5, PR #207).
- **Setup:** As the h12 screen.
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`yp9nytah`](https://wandb.ai/ideas_cv/nano-ame/runs/yp9nytah) | `gate_h16_control_lr8` | h16 AME | control: AME v4, `dff` 4448 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-28 | 3.9 | 2.8857 | the h16 screen's control |
| [`apwaw6a9`](https://wandb.ai/ideas_cv/nano-ame/runs/apwaw6a9) | `gate_h16_Aelem_sig_lr8` | h16 AME | AME v4 + `Aelem_sig`, `dff` 4096 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-28 | 4.0 | 2.8516 | AME v5 at h16; lm-eval scores in W&B |
| [`fsdq700c`](https://wandb.ai/ideas_cv/nano-ame/runs/fsdq700c) | `gate_h16_Aelem_silu_lr8` | h16 AME | AME v4 + `Aelem_silu`, `dff` 4096 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-28 | 4.0 | 2.8721 |  |
| [`hrbsn8bo`](https://wandb.ai/ideas_cv/nano-ame/runs/hrbsn8bo) | `gate_h16_Ahead_sig_lr8` | h16 AME | AME v4 + `Ahead_sig`, `dff` 4448 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-28 | 4.0 | 2.8662 |  |
| [`3t9s3g85`](https://wandb.ai/ideas_cv/nano-ame/runs/3t9s3g85) | `gate_h16_Ahead_silu_lr8` | h16 AME | AME v4 + `Ahead_silu`, `dff` 4448 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-28 | 4.0 | 2.8789 |  |
| [`qjclu1mx`](https://wandb.ai/ideas_cv/nano-ame/runs/qjclu1mx) | `gate_h16_B_sig_lr8` | h16 AME | AME v4 + `B_sig`, `dff` 4096 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-29 | 4.0 | 2.8887 |  |
| [`btcsw2np`](https://wandb.ai/ideas_cv/nano-ame/runs/btcsw2np) | `gate_h16_B_silu_lr8` | h16 AME | AME v4 + `B_silu`, `dff` 4096 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-29 | 4.0 | 2.9453 | blew up, steps 62–79 |
| [`utx33tp9`](https://wandb.ai/ideas_cv/nano-ame/runs/utx33tp9) | `gate_h16_AelemB_sig_lr8` | h16 AME | AME v4 + `AelemB_sig`, `dff` 3744 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-29 | 4.1 | 2.8604 |  |
| [`pnmu6ro2`](https://wandb.ai/ideas_cv/nano-ame/runs/pnmu6ro2) | `gate_h16_AelemB_silu_lr8` | h16 AME | AME v4 + `AelemB_silu`, `dff` 3744 | 2⁻⁸ (banks 2⁻⁶) | entropy, 4 GPUs | 11-29 | 4.1 | 2.9395 | blew up, steps 72–87 |

<a id="e4"></a>

## 4. Attention gates C: the blown-up arms one LR step lower

- **Question:** Do the five arms that blew up train at 2⁻⁹?
- **Outcome:** None blew up; against the control, 1 tie and 4 losses. The four SiLU runs end where their blown-up runs ended.
- **Setup:** As the screens.
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`4tapp9cq`](https://wandb.ai/ideas_cv/nano-ame/runs/4tapp9cq) | `gate_h12_Ahead_sig_lr9` | h12 AME | AME v4 + `Ahead_sig`, `dff` 3328 | 2⁻⁹ (banks 2⁻⁷) | entropy, 1 GPU | 11-30 | 4.0 | 3.1680 | `to1rtqyu` one LR step lower |
| [`wocvbgad`](https://wandb.ai/ideas_cv/nano-ame/runs/wocvbgad) | `gate_h12_Ahead_silu_lr9` | h12 AME | AME v4 + `Ahead_silu`, `dff` 3328 | 2⁻⁹ (banks 2⁻⁷) | entropy, 1 GPU | 11-30 | 4.0 | 3.1846 | `v1p7ci03` one LR step lower |
| [`fer8n66g`](https://wandb.ai/ideas_cv/nano-ame/runs/fer8n66g) | `gate_h12_B_silu_lr9` | h12 AME | AME v4 + `B_silu`, `dff` 3072 | 2⁻⁹ (banks 2⁻⁷) | entropy, 1 GPU | 11-30 | 3.9 | 3.2197 | `1dtc1vj0` one LR step lower |
| [`9bwy5oaa`](https://wandb.ai/ideas_cv/nano-ame/runs/9bwy5oaa) | `gate_h16_B_silu_lr9` | h16 AME | AME v4 + `B_silu`, `dff` 4096 | 2⁻⁹ (banks 2⁻⁷) | entropy, 4 GPUs | 11-30 | 4.0 | 2.9453 | `btcsw2np` one LR step lower |
| [`fxrmm486`](https://wandb.ai/ideas_cv/nano-ame/runs/fxrmm486) | `gate_h16_AelemB_silu_lr9` | h16 AME | AME v4 + `AelemB_silu`, `dff` 3744 | 2⁻⁹ (banks 2⁻⁷) | entropy, 4 GPUs | 11-30 | 4.1 | 2.9404 | `pnmu6ro2` one LR step lower |

<a id="e5"></a>

## 5. Attention gates D: the LR of the gated AME

- **Question:** Does the gated AME want another LR than 2⁻⁸?
- **Outcome:** No, 2⁻⁸ stays best. h12: 2⁻⁷ +0.020 and 2⁻⁹ +0.044 (both timed out, judged on their last 500 steps). h16: 2⁻⁷ +0.035, 2⁻⁹ +0.076 (blew up).
- **Setup:** As the screens.
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`w2rs12pi`](https://wandb.ai/ideas_cv/nano-ame/runs/w2rs12pi) | `gate_ame_h12_Aelem_sig_lr7_v4` | h12 AME | AME v4 + `Aelem_sig`, `dff` 3072 | 2⁻⁷ (banks 2⁻⁵) | LEM, 1 GPU | 12-03 | 7.0 | — | stopped at step 3,559 of 3,815; Slurm TIMEOUT; judged on steps 3,060–3,559 |
| [`cdjiw2xs`](https://wandb.ai/ideas_cv/nano-ame/runs/cdjiw2xs) | `gate_ame_h12_Aelem_sig_lr9_v4` | h12 AME | AME v4 + `Aelem_sig`, `dff` 3072 | 2⁻⁹ (banks 2⁻⁷) | LEM, 1 GPU | 12-03 | 7.0 | — | stopped at step 3,578 of 3,815; Slurm TIMEOUT; judged on steps 3,079–3,578 |
| [`gyfu6879`](https://wandb.ai/ideas_cv/nano-ame/runs/gyfu6879) | `gate_h16_Aelem_sig_lr7` | h16 AME | AME v4 + `Aelem_sig`, `dff` 4096 | 2⁻⁷ (banks 2⁻⁵) | entropy, 4 GPUs | 12-04 | 4.0 | 2.8848 |  |
| [`763tfgy7`](https://wandb.ai/ideas_cv/nano-ame/runs/763tfgy7) | `gate_ame_h16_Aelem_sig_lr9_v4_4gpu_helios` | h16 AME | AME v4 + `Aelem_sig`, `dff` 4096 | 2⁻⁹ (banks 2⁻⁷) | Helios, 4 GPUs | 12-03 | 6.0 | 2.9268 | W&B `crashed` after the last step; blew up at step 148 |

<a id="e6"></a>

## 6. Attention gates E: the same gate on dense

- **Question:** Does `Aelem_sig` help dense too, its `dff` matched?
- **Outcome:** No. At the standard LRs it ties the ungated model (−0.006 h12, −0.003 h16). The gated dense model's best LR is 2⁻⁷ at both sizes, where it ties ungated dense too (−0.018, −0.0145; section F). 2⁻⁶ blew up at both sizes. Dense stays ungated; the gate is an option.
- **Setup:** Dense v3 + the gate.
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`3zlmp3vn`](https://wandb.ai/ideas_cv/nano-ame/runs/3zlmp3vn) | `gate_dense_h12_Aelem_sig_lr6_v3` | h12 dense | dense v3 + `Aelem_sig`, `dff` 2816 | 2⁻⁶ | LEM, 1 GPU | 12-03 | 4.7 | 3.1006 | blew up at step 1,104 |
| [`mn4us9qy`](https://wandb.ai/ideas_cv/nano-ame/runs/mn4us9qy) | `gate_dense_h12_Aelem_sig_lr7_v3` | h12 dense | dense v3 + `Aelem_sig`, `dff` 2816 | 2⁻⁷ | LEM, 1 GPU | 12-03 | 6.5 | 3.0283 |  |
| [`j2f7vqhz`](https://wandb.ai/ideas_cv/nano-ame/runs/j2f7vqhz) | `gate_dense_h12_Aelem_sig_lr8_v3` | h12 dense | dense v3 + `Aelem_sig`, `dff` 2816 | 2⁻⁸ | LEM, 1 GPU | 12-03 | 4.7 | 3.0605 | 1-GPU rerun of `2nzbq4bj` |
| [`2nzbq4bj`](https://wandb.ai/ideas_cv/nano-ame/runs/2nzbq4bj) | `gate_dense_h12_Aelem_sig_lr8_v3_4gpu` | h12 dense | dense v3 + `Aelem_sig`, `dff` 2816 | 2⁻⁸ | LEM, 4 GPUs | 12-02 | 1.1 | 3.1729 | W&B `failed` after the last step; blew up at step 833; rerun on 1 GPU as `j2f7vqhz` |
| [`wob2kyj6`](https://wandb.ai/ideas_cv/nano-ame/runs/wob2kyj6) | `gate_dense_h12_Aelem_sig_lr9_v3` | h12 dense | dense v3 + `Aelem_sig`, `dff` 2816 | 2⁻⁹ | LEM, 1 GPU | 12-03 | 6.5 | 3.1211 |  |
| [`rtag0aeg`](https://wandb.ai/ideas_cv/nano-ame/runs/rtag0aeg) | `gate_dense_h16_Aelem_sig_lr6_v3_4gpu_entropy` | h16 dense | dense v3 + `Aelem_sig`, `dff` 3744 | 2⁻⁶ | entropy, 4 GPUs | 12-04 | 3.3 | 2.9180 | blew up (loss 31 near step 1,910) |
| [`doma3i9b`](https://wandb.ai/ideas_cv/nano-ame/runs/doma3i9b) | `gate_dense_h16_Aelem_sig_lr7_v3_4gpu_entropy` | h16 dense | dense v3 + `Aelem_sig`, `dff` 3744 | 2⁻⁷ | entropy, 4 GPUs | 12-04 | 3.3 | 2.7891 |  |
| [`pwqbzk5k`](https://wandb.ai/ideas_cv/nano-ame/runs/pwqbzk5k) | `gate_dense_h16_Aelem_sig_lr8_v3_4gpu_helios` | h16 dense | dense v3 + `Aelem_sig`, `dff` 3744 | 2⁻⁸ | Helios, 4 GPUs | 12-02 | 4.9 | 2.8008 |  |
| [`41hy3cnn`](https://wandb.ai/ideas_cv/nano-ame/runs/41hy3cnn) | `gate_dense_h16_Aelem_sig_lr9_v3_4gpu` | h16 dense | dense v3 + `Aelem_sig`, `dff` 3744 | 2⁻⁹ | LEM, 4 GPUs | 12-03 | 5.4 | 2.8408 |  |
| [`0zduqfn2`](https://wandb.ai/ideas_cv/nano-ame/runs/0zduqfn2) | `gate_dense_h16_Aelem_sig_lr10_v3_4gpu_helios` | h16 dense | dense v3 + `Aelem_sig`, `dff` 3744 | 2⁻¹⁰ | Helios, 4 GPUs | 12-03 | 5.2 | 2.8984 | W&B `crashed` after the last step |

<a id="e7"></a>

## 7. Attention gates F: ungated dense at the gated model's LRs

- **Question:** The ungated twins of section E's LRs (Maciej, 2026-12-05).
- **Outcome:** Dense's best LR is 2⁻⁷ at h12 and h16, with the gate or without. The standard dense LRs (2⁻⁸ at h12, 2⁻⁹ at h16) trail it by 0.020 and 0.044. 2⁻⁶ blew up at h16.
- **Setup:** Dense v3. Its runs at the standard LRs are the standard baselines `m8iemgcw` (h12) and `l8anei0x` (h16).
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`1wz6e9kc`](https://wandb.ai/ideas_cv/nano-ame/runs/1wz6e9kc) | `std_dense_h12_lr6_v3` | h12 dense | dense v3, no gate | 2⁻⁶ | LEM, 1 GPU | 12-06 | 3.8 | 3.0713 |  |
| [`pc13v40d`](https://wandb.ai/ideas_cv/nano-ame/runs/pc13v40d) | `std_dense_h12_lr7_v3` | h12 dense | dense v3, no gate | 2⁻⁷ | LEM, 1 GPU | 12-06 | 4.0 | 3.0430 | lm-eval scores in W&B |
| [`u2ps18mb`](https://wandb.ai/ideas_cv/nano-ame/runs/u2ps18mb) | `std_dense_h16_lr6_v3_4gpu_entropy` | h16 dense | dense v3, no gate | 2⁻⁶ | entropy, 4 GPUs | 12-06 | 3.2 | 2.8809 | blew up (loss 9.5 at step 1,399) |
| [`ykvdysy0`](https://wandb.ai/ideas_cv/nano-ame/runs/ykvdysy0) | `std_dense_h16_lr7_v3_4gpu_entropy` | h16 dense | dense v3, no gate | 2⁻⁷ | entropy, 4 GPUs | 12-06 | 3.2 | 2.7959 | lm-eval scores in W&B |
| [`aomp869g`](https://wandb.ai/ideas_cv/nano-ame/runs/aomp869g) | `std_dense_h16_lr8_v3_4gpu_entropy` | h16 dense | dense v3, no gate | 2⁻⁸ | entropy, 4 GPUs | 12-06 | 3.2 | 2.8350 |  |

<a id="e8"></a>

## 8. AME KV-cache variants: half of dense's cache

- **Question:** Can AME cache half of what dense caches? Options `gqa` and `gqka`, on `ame_main` since 2026-12-19.
- **Outcome:** Half the cache costs about 0.02: `gqa` +0.017 and `gqka` +0.018 on average against AME v5; only `gqka` at h12 (+0.029) is outside the tie band. Separate keys (`gqka`) buy nothing over `gqa`.
- **Setup:** AME v5 (`Aelem_sig`) with H/2 value heads; `dff` re-matched. References: `f61hxi18` and `apwaw6a9`, from gate screens A and B.
- **Record:** [ame_implementation.md](ame_implementation.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`0tr5d8zk`](https://wandb.ai/ideas_cv/nano-ame/runs/0tr5d8zk) | `kv_ame_gqa_h12_lr8_v5` | h12 AME | `gqa`: keys and values grouped as dense's; `dff` 3200 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 12-16 | 4.7 | 3.1289 | spike at steps 280–283 |
| [`oqir5gzy`](https://wandb.ai/ideas_cv/nano-ame/runs/oqir5gzy) | `kv_ame_gqka_h12_lr8_v5` | h12 AME | `gqka`: values grouped, a key per query head; `dff` 3200 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 12-16 | 4.8 | 3.1465 |  |
| [`8qox0xs1`](https://wandb.ai/ideas_cv/nano-ame/runs/8qox0xs1) | `kv_ame_gqa_h16_lr8_v5_4gpu` | h16 AME | `gqa`: keys and values grouped as dense's; `dff` 4256 | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 12-16 | 4.3 | 2.8750 |  |
| [`v9310pxn`](https://wandb.ai/ideas_cv/nano-ame/runs/v9310pxn) | `kv_ame_gqka_h16_lr8_v5_4gpu` | h16 AME | `gqka`: values grouped, a key per query head; `dff` 4256 | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 12-16 | 4.5 | 2.8594 |  |

<a id="e9"></a>

## 9. AME bank width: the length of the query and key vectors

- **Question:** How much does the banks' size move the loss? Option `bank_dhead`, on `ame_main` since 2026-12-19.
- **Outcome:** Four times the width (256) gains −0.019 (h12) and −0.023 (h16) against 64, for about twice the training time. Twice the width ties; half costs 0.013–0.016.
- **Setup:** AME v5 (`Aelem_sig`), `dff` unchanged, the LR not re-tuned for the width. Width 64 is `f61hxi18` and `apwaw6a9`, from gate screens A and B.
- **Record:** [ame_implementation.md](ame_implementation.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`ap0107hf`](https://wandb.ai/ideas_cv/nano-ame/runs/ap0107hf) | `bw_ame_qk32_h12_lr8_v5` | h12 AME | `bank_dhead` 32 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 12-16 | 4.3 | 3.1348 |  |
| [`ebn5vv6k`](https://wandb.ai/ideas_cv/nano-ame/runs/ebn5vv6k) | `bw_ame_qk128_h12_lr8_v5` | h12 AME | `bank_dhead` 128 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 12-16 | 5.5 | 3.1738 | spike at steps 216–251; its repeat `tjuezl93` ends 0.059 lower |
| [`tjuezl93`](https://wandb.ai/ideas_cv/nano-ame/runs/tjuezl93) | `bw_ame_qk128_h12_lr8_v5` | h12 AME | `bank_dhead` 128 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 12-16 | 5.3 | 3.1152 | repeat of `ebn5vv6k` |
| [`sq3rfpsc`](https://wandb.ai/ideas_cv/nano-ame/runs/sq3rfpsc) | `bw_ame_qk256_h12_lr8_v5` | h12 AME | `bank_dhead` 256 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 12-16 | 8.1 | 3.1025 |  |
| [`y99416re`](https://wandb.ai/ideas_cv/nano-ame/runs/y99416re) | `bw_ame_qk32_h16_lr8_v5_4gpu` | h16 AME | `bank_dhead` 32 | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 12-16 | 3.9 | 2.8652 |  |
| [`8w7uda6m`](https://wandb.ai/ideas_cv/nano-ame/runs/8w7uda6m) | `bw_ame_qk128_h16_lr8_v5_4gpu` | h16 AME | `bank_dhead` 128 | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 12-16 | 5.2 | 2.8486 |  |
| [`o67pssfu`](https://wandb.ai/ideas_cv/nano-ame/runs/o67pssfu) | `bw_ame_qk256_h16_lr8_v5_4gpu` | h16 AME | `bank_dhead` 256 | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 12-16 | 8.4 | 2.8340 |  |
