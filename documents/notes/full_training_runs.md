# Every full training of the dense and AME models

**Status: complete for 2026-11-06 → 2026-12-16: 196 runs, 188 trained to their last step and 8 stopped early.** Generated from W&B on 2026-12-17 by [full_training_runs.py](../scripts/full_training_runs.py), which stops on any full-length run it cannot place: to add new runs, list them there and run it again.

- **What is here:** every run in W&B `ideas_cv/nano-ame` and `ideas_cv/nano-ame-parity` configured for its size's whole token budget, at batch 512 × 2,048 tokens: h12 3,815 steps (4B tokens), h16 7,630 (8B), h20 15,259 (16B). All have seed 123, except S2-N (124).
- **What is not:** any run configured for fewer steps (smoke and short tests), the MFU benchmarks (`nano-mfu-audit`), and `llm-random-test`, which holds other people's runs (e.g. Janek's `h16_chinchilla`, at sequence length 1,024) and test runs.
- **Columns:** LR is 2⁻ⁿ, with AME's banks in brackets when they train faster. *Where* is the cluster and GPU count; *Start* the day the run began (CET, 2026); *Hours* the W&B runtime. `final_ce` is the held-out loss at the end, rounded through bf16: ±0.008 a run.
- **Eras** ([comparing-runs.md](../concepts/comparing-runs.md#which-runs-pair)):
  - **A**, 2026-11-06 → 11-22: the experiment runs and standard v1. One init and one held-out set; runs pair at equal seed, batch and sequence length.
  - **B**, 2026-11-26: standard v2, each model part initialized from its own seed. Same data and held-out set as A, so `final_ce` compares with A; a paired gap shares A's data order but not its init.
  - **C**, 2026-11-27 on: the spread held-out set (PR #200), which also moved the training rows. C pairs with nothing before it, and its `final_ce` scores other samples: compare C only with C.
- **The gaps in the outcomes** are the records' numbers. Mostly they are paired gaps: the mean train-loss difference over the last 500 steps of two runs that pair. The bank gates use the common evaluator (the unrounded held-out loss). Either can differ from the tables' `final_ce` differences by 0.01–0.02. Within 0.022 is a tie (AME h12's band; dense has none measured).

## Experiments

| # | Experiment | Era | Models | Sizes | Dates | Runs | Outcome |
|---:|---|---|---|---|---|---|---|
| 1 | [Stage 1: dense against the simplest AME](#e1) | A | dense, AME | h12 | 11-06 | 17 | Dense best at 2⁻⁸ (2.9824); AME without a position signal at 2⁻⁶, 1.28 behind |
| 2 | [Stage 2: AME's position signal and the KV shift](#e2) | A | dense, AME | h12 | 11-06 | 11 | ALiBi + KV shift (PS) best: 3.1250 at 2⁻⁸, +0.143 behind dense |
| 3 | [Stage 1b: Stage 1 at h16](#e3) | A | dense, AME | h16 | 11-06 | 6 | Dense best at 2⁻⁹ (2.7441) |
| 4 | [Stage 2b: Stage 2 at h16](#e4) | A | AME | h16 | 11-06 → 11-07 | 7 | PS best at 2⁻⁸ (2.8594), +0.115 behind dense |
| 5 | [Stage 1c: dense LR grid at h20](#e5) | A | dense | h20 | 11-08 | 3 | Dense best at 2⁻⁹ (2.5059) |
| 6 | [Stage 2c: AME (PS) LR grid at h20](#e6) | A | AME | h20 | 11-09 | 4 | PS best at 2⁻⁸ (2.5596), +0.054 behind dense |
| 7 | [Efficiency-parity audit: do AME's speed-ups cost loss?](#e7) | A | dense, AME | h12 | 11-07 | 20 + 4 stopped | No: AME's own efficiency changes cost nothing; 14 AME runs within 0.015 |
| 8 | [Bank gates, stage 1](#e8) | A | AME | h12, h16 | 11-07 | 8 | Gates seemed to gain 0.09–0.11; stage 2 traced it to the σ = 0.01 init |
| 9 | [AME banks at 4× the LR](#e9) | A | AME | h12, h16 | 11-07 | 2 | Banks at 4× the LR: −0.031 (h12), −0.028 (h16); kept |
| 10 | [Bank gates, stage 2: the init or the gate?](#e10) | A | AME | h12 | 11-08 | 4 | σ = 0.01 with no gate gives all the gain (−0.0895) |
| 11 | [Init ablation: a new init bundle](#e11) | A | dense, AME | h12, h16 | 11-08 → 11-10 | 13 | New init rejected; AME's loss came from the Xavier embedding |
| 12 | [Document mask](#e12) | A | dense, AME | h12 | 11-10 | 2 + 2 stopped | About −0.02 for +12% time per step; rejected 2026-11-21 |
| 13 | [Bank σ grid: AME's bank init scale](#e13) | A | AME | h12 | 11-14 → 11-19 | 16 | Plateau from σ = 1e-5 to 0.0178; σ = 1e-4 chosen |
| 14 | [Settle runs: the standard-model digest's open items](#e14) | A | dense, AME | h12, h16 | 11-19 → 11-20 | 8 | Dense: KV shift −0.022, QK-norm a tie; dense h16 best at 2⁻⁹ |
| 15 | [Standard models v1: the reproduction before the merge](#e15) | A | dense, AME | h12 | 11-21 → 11-22 | 3 | Dense reproduced; AME spiked, its rerun tied |
| 16 | [Standard v2: each model part inits from its own seed (U11)](#e16) | B | dense, AME | h12 | 11-26 | 2 | v2 init ties v1 |
| 17 | [Standard baselines: AME v4 against dense v3](#e17) | C | dense, AME | h12, h16, h20 | 11-27 → 11-30 | 11 | AME v4 trails dense: +0.070, +0.032, +0.047; 1 GPU ties 4 |
| 18 | [Attention gates A: the screen at h12](#e18) | C | AME | h12 | 11-27 → 11-28 | 9 | `Aelem_sig` the only win (−0.029) |
| 19 | [Attention gates B: the screen at h16](#e19) | C | AME | h16 | 11-28 → 11-29 | 9 | `Aelem_sig` wins again (−0.035) and becomes AME v5 |
| 20 | [Attention gates C: the blown-up arms one LR step lower](#e20) | C | AME | h12, h16 | 11-30 | 5 | No blow-ups at 2⁻⁹, and no gains |
| 21 | [Attention gates D: the LR of the gated AME](#e21) | C | AME | h12, h16 | 12-03 → 12-04 | 2 + 2 stopped | Gated AME keeps 2⁻⁸ |
| 22 | [Attention gates E: the same gate on dense](#e22) | C | dense | h12, h16 | 12-02 → 12-04 | 10 | The gate ties on dense; not kept |
| 23 | [Attention gates F: ungated dense at the gated model's LRs](#e23) | C | dense | h12, h16 | 12-06 | 5 | Dense's best LR is 2⁻⁷ at h12 and h16 |
| 24 | [AME KV-cache variants: half of dense's cache](#e24) | C | AME | h12, h16 | 12-16 | 4 | Half the cache costs about 0.02; `gqka` no better than `gqa` |
| 25 | [AME bank width: the length of the query and key vectors](#e25) | C | AME | h12, h16 | 12-16 | 7 | 4× the width: −0.019 (h12), −0.023 (h16) for about 2× the time |

<a id="e1"></a>

## 1. Stage 1: dense against the simplest AME

- **Question:** How far is AME without any position signal from dense, each at its best LR?
- **Outcome:** Dense is best at 2⁻⁸ (2.9824), AME without a position signal at 2⁻⁶ (4.2656): 1.283 behind. Dense at 2⁻⁷ stuck near a loss of 6 for 900 steps. Stage 2 ran at 2⁻⁹ for both models, by Maciej's decision.
- **Era A.** AME banks at σ = 1 and the base LR, the defaults then.
- **Record:** [stage_1_report.md](archive/stage_1_report.md), [stage_runs.md](archive/stage_runs.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`l7iznfkf`](https://wandb.ai/ideas_cv/nano-ame/runs/l7iznfkf) | `s1_d_h12_lr13` | h12 dense | S1-D: dense, RoPE | 2⁻¹³ | LEM, 1 GPU | 11-06 | 3.7 | 3.8301 |  |
| [`4k9jtp9b`](https://wandb.ai/ideas_cv/nano-ame/runs/4k9jtp9b) | `s1_d_h12_lr12` | h12 dense | S1-D: dense, RoPE | 2⁻¹² | LEM, 1 GPU | 11-06 | 3.7 | 3.5215 |  |
| [`v34fc3g7`](https://wandb.ai/ideas_cv/nano-ame/runs/v34fc3g7) | `s1_d_h12_lr11` | h12 dense | S1-D: dense, RoPE | 2⁻¹¹ | LEM, 1 GPU | 11-06 | 3.7 | 3.3027 |  |
| [`y451s5xq`](https://wandb.ai/ideas_cv/nano-ame/runs/y451s5xq) | `s1_d_h12_lr10` | h12 dense | S1-D: dense, RoPE | 2⁻¹⁰ | LEM, 1 GPU | 11-06 | 3.7 | 3.2002 |  |
| [`ovy19sqp`](https://wandb.ai/ideas_cv/nano-ame/runs/ovy19sqp) | `s1_d_h12_lr9` | h12 dense | S1-D: dense, RoPE | 2⁻⁹ | LEM, 1 GPU | 11-06 | 3.7 | 3.0244 |  |
| [`x0xlqroj`](https://wandb.ai/ideas_cv/nano-ame/runs/x0xlqroj) | `s1_d_h12_lr8` | h12 dense | S1-D: dense, RoPE | 2⁻⁸ | LEM, 1 GPU | 11-06 | 3.7 | 2.9824 | the dense h12 reference of later experiments; spike episode at steps 194–203 |
| [`6ldjhbyd`](https://wandb.ai/ideas_cv/nano-ame/runs/6ldjhbyd) | `s1_d_h12_lr7` | h12 dense | S1-D: dense, RoPE | 2⁻⁷ | LEM, 1 GPU | 11-06 | 3.7 | 4.2734 | stuck near a loss of 6 for 900 steps |
| [`ssdlz0nk`](https://wandb.ai/ideas_cv/nano-ame/runs/ssdlz0nk) | `s1_a0_h12_lr13` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻¹³ | LEM, 1 GPU | 11-06 | 4.0 | 4.9844 |  |
| [`h45qwv5g`](https://wandb.ai/ideas_cv/nano-ame/runs/h45qwv5g) | `s1_a0_h12_lr12` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻¹² | LEM, 1 GPU | 11-06 | 4.1 | 4.7715 |  |
| [`0cdw01vh`](https://wandb.ai/ideas_cv/nano-ame/runs/0cdw01vh) | `s1_a0_h12_lr11` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻¹¹ | LEM, 1 GPU | 11-06 | 4.1 | 4.6387 |  |
| [`ncfg11gm`](https://wandb.ai/ideas_cv/nano-ame/runs/ncfg11gm) | `s1_a0_h12_lr10` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻¹⁰ | LEM, 1 GPU | 11-06 | 4.0 | 4.5137 |  |
| [`p5u294hj`](https://wandb.ai/ideas_cv/nano-ame/runs/p5u294hj) | `s1_a0_h12_lr9` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻⁹ | LEM, 1 GPU | 11-06 | 4.0 | 4.4316 |  |
| [`tuvcps1y`](https://wandb.ai/ideas_cv/nano-ame/runs/tuvcps1y) | `s1_a0_h12_lr8` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻⁸ | LEM, 1 GPU | 11-06 | 4.0 | 4.3711 |  |
| [`5bvmqr0l`](https://wandb.ai/ideas_cv/nano-ame/runs/5bvmqr0l) | `s1_a0_h12_lr7` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻⁷ | LEM, 1 GPU | 11-06 | 4.1 | 4.3262 |  |
| [`lr528luy`](https://wandb.ai/ideas_cv/nano-ame/runs/lr528luy) | `s1_a0_h12_lr6` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻⁶ | LEM, 1 GPU | 11-06 | 4.0 | 4.2656 |  |
| [`lj0xg6yj`](https://wandb.ai/ideas_cv/nano-ame/runs/lj0xg6yj) | `s1_a0_h12_lr5` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻⁵ | LEM, 1 GPU | 11-06 | 4.1 | 4.4512 |  |
| [`vla8p16s`](https://wandb.ai/ideas_cv/nano-ame/runs/vla8p16s) | `s1_a0_h12_lr4` | h12 AME | S1-A0: AME, no position signal (ALiBi slopes 0), no KV shift | 2⁻⁴ | LEM, 1 GPU | 11-06 | 4.1 | 4.5215 |  |

<a id="e2"></a>

## 2. Stage 2: AME's position signal and the KV shift

- **Question:** Which does AME need: ALiBi, the KV shift, or both? And how does dense do without RoPE?
- **Outcome:** ALiBi with the KV shift (PS) is the best AME at 2⁻⁹ and at 2⁻⁸. Its best is 3.1250 at 2⁻⁸, +0.143 behind dense's best. Dense without RoPE: 3.3027 at 2⁻⁹, against 3.0244 with RoPE.
- **Era A.** AME banks at σ = 1 and the base LR.
- **Record:** [stage_2_report.md](archive/stage_2_report.md), [stage_runs.md](archive/stage_runs.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`fqzr01mh`](https://wandb.ai/ideas_cv/nano-ame/runs/fqzr01mh) | `s2_n_h12_lr9.0_seed124` | h12 AME | S2-N: S1-A0 at seed 124 | 2⁻⁹ | LEM, 1 GPU | 11-06 | 4.0 | 4.1992 |  |
| [`0rbp1bju`](https://wandb.ai/ideas_cv/nano-ame/runs/0rbp1bju) | `s2_p_h12_lr9.0` | h12 AME | S2-P: AME + ALiBi | 2⁻⁹ | LEM, 1 GPU | 11-06 | 4.0 | 3.2979 |  |
| [`z7f5bsuo`](https://wandb.ai/ideas_cv/nano-ame/runs/z7f5bsuo) | `s2_p_h12_lr8.0` | h12 AME | S2-P: AME + ALiBi | 2⁻⁸ | LEM, 1 GPU | 11-06 | 4.1 | 3.2480 |  |
| [`r6lxbmtd`](https://wandb.ai/ideas_cv/nano-ame/runs/r6lxbmtd) | `s2_s_h12_lr9.0` | h12 AME | S2-S: AME + KV shift, no ALiBi | 2⁻⁹ | LEM, 1 GPU | 11-06 | 4.2 | 3.9385 |  |
| [`4fvk32q7`](https://wandb.ai/ideas_cv/nano-ame/runs/4fvk32q7) | `s2_s_h12_lr8.0` | h12 AME | S2-S: AME + KV shift, no ALiBi | 2⁻⁸ | LEM, 1 GPU | 11-06 | 4.3 | 3.9346 |  |
| [`p1oslt5b`](https://wandb.ai/ideas_cv/nano-ame/runs/p1oslt5b) | `s2_ps_h12_lr10.0` | h12 AME | S2-PS: AME + ALiBi + KV shift | 2⁻¹⁰ | LEM, 1 GPU | 11-06 | 4.2 | 3.2959 |  |
| [`ublx3ion`](https://wandb.ai/ideas_cv/nano-ame/runs/ublx3ion) | `s2_ps_h12_lr9.0` | h12 AME | S2-PS: AME + ALiBi + KV shift | 2⁻⁹ | LEM, 1 GPU | 11-06 | 4.2 | 3.1865 |  |
| [`doi36p8k`](https://wandb.ai/ideas_cv/nano-ame/runs/doi36p8k) | `s2_ps_h12_lr8.0` | h12 AME | S2-PS: AME + ALiBi + KV shift | 2⁻⁸ | LEM, 1 GPU | 11-06 | 4.2 | 3.1250 | the AME h12 reference of later experiments |
| [`zdlmmz7n`](https://wandb.ai/ideas_cv/nano-ame/runs/zdlmmz7n) | `s2_ps_h12_lr7.0` | h12 AME | S2-PS: AME + ALiBi + KV shift | 2⁻⁷ | LEM, 1 GPU | 11-06 | 4.2 | 3.2031 |  |
| [`egvqspym`](https://wandb.ai/ideas_cv/nano-ame/runs/egvqspym) | `s2_ps_h12_lr6.0` | h12 AME | S2-PS: AME + ALiBi + KV shift | 2⁻⁶ | LEM, 1 GPU | 11-06 | 4.2 | 3.1348 |  |
| [`b93tal8j`](https://wandb.ai/ideas_cv/nano-ame/runs/b93tal8j) | `s2_d0_h12_lr9.0` | h12 dense | S2-D0: dense without RoPE (NoPE) | 2⁻⁹ | LEM, 1 GPU | 11-06 | 3.6 | 3.3027 |  |

<a id="e3"></a>

## 3. Stage 1b: Stage 1 at h16

- **Question:** Dense and AME without a position signal at h16: the best LR of each.
- **Outcome:** Dense is best at 2⁻⁹ (2.7441), at the grid's edge; 2⁻⁸ ran later as settle run 6 and never recovered from its spikes. AME without a position signal: 3.9746 at best, at 2⁻⁹.
- **Era A.** AME banks at σ = 1 and the base LR.
- **Record:** [stage_1b_report.md](archive/stage_1b_report.md), [stage_runs.md](archive/stage_runs.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`7rd0xax5`](https://wandb.ai/ideas_cv/nano-ame/runs/7rd0xax5) | `s1b_d_h16_lr11` | h16 dense | S1b-D: dense, RoPE | 2⁻¹¹ | LEM, 1 GPU | 11-06 | 13.2 | 2.9600 |  |
| [`8jm0qkjs`](https://wandb.ai/ideas_cv/nano-ame/runs/8jm0qkjs) | `s1b_d_h16_lr10` | h16 dense | S1b-D: dense, RoPE | 2⁻¹⁰ | LEM, 1 GPU | 11-06 | 13.2 | 2.8438 |  |
| [`eh2sjsh7`](https://wandb.ai/ideas_cv/nano-ame/runs/eh2sjsh7) | `s1b_d_h16_lr9` | h16 dense | S1b-D: dense, RoPE | 2⁻⁹ | LEM, 1 GPU | 11-06 | 13.2 | 2.7441 | the dense h16 reference |
| [`7ujg1z77`](https://wandb.ai/ideas_cv/nano-ame/runs/7ujg1z77) | `s1b_a0_h16_lr11` | h16 AME | S1b-A0: AME, no position signal, no KV shift | 2⁻¹¹ | LEM, 1 GPU | 11-06 | 14.4 | 4.2227 |  |
| [`v76wb0e1`](https://wandb.ai/ideas_cv/nano-ame/runs/v76wb0e1) | `s1b_a0_h16_lr10` | h16 AME | S1b-A0: AME, no position signal, no KV shift | 2⁻¹⁰ | LEM, 1 GPU | 11-06 | 14.4 | 4.0664 |  |
| [`n15qni7a`](https://wandb.ai/ideas_cv/nano-ame/runs/n15qni7a) | `s1b_a0_h16_lr9` | h16 AME | S1b-A0: AME, no position signal, no KV shift | 2⁻⁹ | LEM, 1 GPU | 11-06 | 14.5 | 3.9746 |  |

<a id="e4"></a>

## 4. Stage 2b: Stage 2 at h16

- **Question:** ALiBi, the KV shift and both, at h16.
- **Outcome:** PS is best at 2⁻⁸ (2.8594), at the grid's edge: +0.115 behind dense's best.
- **Era A.** AME banks at σ = 1 and the base LR.
- **Record:** [stage_2b_report.md](archive/stage_2b_report.md), [stage_runs.md](archive/stage_runs.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`le2dr3r6`](https://wandb.ai/ideas_cv/nano-ame/runs/le2dr3r6) | `s2b_p_h16_lr8.0` | h16 AME | S2b-P: AME + ALiBi | 2⁻⁸ | LEM, 1 GPU | 11-07 | 14.5 | 2.9404 |  |
| [`eedqxi1j`](https://wandb.ai/ideas_cv/nano-ame/runs/eedqxi1j) | `s2b_p_h16_lr9.0` | h16 AME | S2b-P: AME + ALiBi | 2⁻⁹ | LEM, 1 GPU | 11-06 | 14.4 | 2.9834 |  |
| [`eeuebwsj`](https://wandb.ai/ideas_cv/nano-ame/runs/eeuebwsj) | `s2b_s_h16_lr8.0` | h16 AME | S2b-S: AME + KV shift, no ALiBi | 2⁻⁸ | LEM, 1 GPU | 11-07 | 15.0 | 3.3721 |  |
| [`c2tjvh5w`](https://wandb.ai/ideas_cv/nano-ame/runs/c2tjvh5w) | `s2b_s_h16_lr9.0` | h16 AME | S2b-S: AME + KV shift, no ALiBi | 2⁻⁹ | LEM, 1 GPU | 11-06 | 15.0 | 3.4658 |  |
| [`kxt7oe48`](https://wandb.ai/ideas_cv/nano-ame/runs/kxt7oe48) | `s2b_ps_h16_lr10.0` | h16 AME | S2b-PS: AME + ALiBi + KV shift | 2⁻¹⁰ | LEM, 1 GPU | 11-07 | 15.0 | 2.9688 |  |
| [`rv4xqzap`](https://wandb.ai/ideas_cv/nano-ame/runs/rv4xqzap) | `s2b_ps_h16_lr9.0` | h16 AME | S2b-PS: AME + ALiBi + KV shift | 2⁻⁹ | LEM, 1 GPU | 11-06 | 15.0 | 2.8965 |  |
| [`hjw7znbz`](https://wandb.ai/ideas_cv/nano-ame/runs/hjw7znbz) | `s2b_ps_h16_lr8.0` | h16 AME | S2b-PS: AME + ALiBi + KV shift | 2⁻⁸ | LEM, 1 GPU | 11-07 | 15.1 | 2.8594 | the AME h16 reference |

<a id="e5"></a>

## 5. Stage 1c: dense LR grid at h20

- **Question:** Dense's best LR at h20.
- **Outcome:** Best at 2⁻⁹ (2.5059); 2⁻¹⁰ gives 2.5098 and 2⁻⁸ 2.8252.
- **Era A.** 4 GPUs.
- **Record:** [stage_1c_report.md](archive/stage_1c_report.md), [stage_runs.md](archive/stage_runs.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`mona5up0`](https://wandb.ai/ideas_cv/nano-ame/runs/mona5up0) | `s1c_d_h20_lr10` | h20 dense | S1c-D: dense, RoPE | 2⁻¹⁰ | LEM, 4 GPUs | 11-08 | 11.1 | 2.5098 |  |
| [`1x82rzby`](https://wandb.ai/ideas_cv/nano-ame/runs/1x82rzby) | `s1c_d_h20_lr9` | h20 dense | S1c-D: dense, RoPE | 2⁻⁹ | LEM, 4 GPUs | 11-08 | 11.2 | 2.5059 |  |
| [`abtjvllm`](https://wandb.ai/ideas_cv/nano-ame/runs/abtjvllm) | `s1c_d_h20_lr8` | h20 dense | S1c-D: dense, RoPE | 2⁻⁸ | LEM, 4 GPUs | 11-08 | 11.1 | 2.8252 |  |

<a id="e6"></a>

## 6. Stage 2c: AME (PS) LR grid at h20

- **Question:** The best AME at h20, and its gap to dense.
- **Outcome:** Best at 2⁻⁸ (2.5596), +0.054 behind dense's best. The gap shrinks with size: +0.143 (h12), +0.115 (h16), +0.054 (h20).
- **Era A.** AME banks at σ = 1 and the base LR; 4 GPUs, the banks sharded over them (`mem_parallel_size` 4).
- **Record:** [stage_2c_report.md](archive/stage_2c_report.md), [stage_runs.md](archive/stage_runs.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`5xclzzfy`](https://wandb.ai/ideas_cv/nano-ame/runs/5xclzzfy) | `s2c_ps_h20_lr10.0` | h20 AME | S2c-PS: AME + ALiBi + KV shift | 2⁻¹⁰ | LEM, 4 GPUs | 11-09 | 13.4 | 2.6318 |  |
| [`g3gw9wru`](https://wandb.ai/ideas_cv/nano-ame/runs/g3gw9wru) | `s2c_ps_h20_lr9.0` | h20 AME | S2c-PS: AME + ALiBi + KV shift | 2⁻⁹ | LEM, 4 GPUs | 11-09 | 13.4 | 2.5762 |  |
| [`tg4h4g66`](https://wandb.ai/ideas_cv/nano-ame/runs/tg4h4g66) | `s2c_ps_h20_lr8.0` | h20 AME | S2c-PS: AME + ALiBi + KV shift | 2⁻⁸ | LEM, 4 GPUs | 11-09 | 13.5 | 2.5596 |  |
| [`40cdf2te`](https://wandb.ai/ideas_cv/nano-ame/runs/40cdf2te) | `s2c_ps_h20_lr7.0` | h20 AME | S2c-PS: AME + ALiBi + KV shift | 2⁻⁷ | LEM, 4 GPUs | 11-09 | 13.5 | 2.5928 |  |

<a id="e7"></a>

## 7. Efficiency-parity audit: do AME's speed-ups cost loss?

- **Question:** Do the efficiency changes that only AME has (A1–A7, among them the bf16 compute copy) change its loss, and does fp32 attention help AME more than dense? W&B project `nano-ame-parity`.
- **Outcome:** No AME-only change is harmful. All 14 AME runs, six implementation variants, end within 0.015 of each other. The six dense runs span 0.27: D-B1 spiked at step 354, and D-B3 trained 0.3 nats slower after a bump at step 83.
- **Era A.** AME is S2-PS, dense S1-D; banks at σ = 1 and the base LR.
- **Record:** [ame_efficiency_parity_report.md](archive/ame_efficiency_parity_report.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`u1zpx7lt`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/u1zpx7lt) | `parity_full_ame_b1` | h12 AME | AME-B1: production | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.9 | 3.1396 |  |
| [`s65ebe41`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/s65ebe41) | `parity_full_ame_b2` | h12 AME | AME-B2: production | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.8 | 3.1250 |  |
| [`w4hmw00o`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/w4hmw00o) | `parity_full_ame_b3` | h12 AME | AME-B3: production | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.8 | 3.1328 |  |
| [`jyvd2cza`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/jyvd2cza) | `parity_full_p1_1` | h12 AME | P1-1, first try | 2⁻⁸ | entropy, 1 GPU | 11-07 | 1.6 | — | stopped at step 1,499 of 3,815; killed by the `/home` quota; rerun `c7vyd1n7` |
| [`c7vyd1n7`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/c7vyd1n7) | `parity_full_p1_1` | h12 AME | P1-1: production without the bf16 compute copy | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.9 | 3.1387 |  |
| [`1flt0emv`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/1flt0emv) | `parity_full_p1_2` | h12 AME | P1-2: production without the bf16 compute copy | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.9 | 3.1260 |  |
| [`t6cqf6fy`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/t6cqf6fy) | `parity_full_p1_3` | h12 AME | P1-3: production without the bf16 compute copy | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.9 | 3.1328 |  |
| [`zavr33un`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/zavr33un) | `parity_full_pref` | h12 AME | P-REF: P1 with the reference attention, micro-batch 8 × 64 | 2⁻⁸ | entropy, 1 GPU | 11-07 | 10.5 | 3.1396 |  |
| [`csqalshd`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/csqalshd) | `parity_full_p1_16_1` | h12 AME | P1-16_1: P1 at micro-batch 16 | 2⁻⁸ | entropy, 1 GPU | 11-07 | 4.1 | 3.1270 |  |
| [`lj95a1s3`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/lj95a1s3) | `parity_full_p1_16_2` | h12 AME | P1-16_2: P1 at micro-batch 16 | 2⁻⁸ | entropy, 1 GPU | 11-07 | 4.1 | 3.1377 |  |
| [`3hdjxbzb`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/3hdjxbzb) | `parity_full_p1_16_3` | h12 AME | P1-16_3: P1 at micro-batch 16 | 2⁻⁸ | entropy, 1 GPU | 11-07 | 4.1 | 3.1260 |  |
| [`6nxdqwme`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/6nxdqwme) | `parity_full_p0b` | h12 AME | P0b: production at micro-batch 16 × 32 | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.9 | 3.1289 |  |
| [`zl5jv2n3`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/zl5jv2n3) | `parity_full_ame_f1` | h12 AME | AME-F1, first try | 2⁻⁸ | entropy, 1 GPU | 11-07 | 0.3 | — | stopped at step 22 of 3,815; 10× slow on flex's IEEE fp32 kernel, cancelled; rerun `gcfv6q7a` with tf32x3 |
| [`gcfv6q7a`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/gcfv6q7a) | `parity_full_ame_f1` | h12 AME | AME-F1: P1 + fp32 attention (tf32x3), micro-batch 16 | 2⁻⁸ | entropy, 1 GPU | 11-07 | 8.2 | 3.1387 |  |
| [`w34pnud9`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/w34pnud9) | `parity_full_ame_f2` | h12 AME | AME-F2: P1 + fp32 attention (tf32x3), micro-batch 16 | 2⁻⁸ | entropy, 1 GPU | 11-07 | 8.2 | 3.1348 |  |
| [`hvq14082`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/hvq14082) | `parity_full_ame_f3` | h12 AME | AME-F3: P1 + fp32 attention (tf32x3), micro-batch 16 | 2⁻⁸ | entropy, 1 GPU | 11-07 | 8.2 | 3.1396 |  |
| [`r86x2cjb`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/r86x2cjb) | `parity_full_db1` | h12 dense | D-B1: dense production | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.4 | 3.0439 | spike at step 354 |
| [`0w2whzba`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/0w2whzba) | `parity_full_db2` | h12 dense | D-B2: dense production | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.4 | 2.9688 |  |
| [`1uld8i4r`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/1uld8i4r) | `parity_full_db3` | h12 dense | D-B3: dense production | 2⁻⁸ | entropy, 1 GPU | 11-07 | 3.4 | 3.2412 | a bump at step 83, then 0.3 nats slower |
| [`vzfga5w2`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/vzfga5w2) | `parity_full_df1` | h12 dense | D-F1: dense, fp32 attention | 2⁻⁸ | entropy, 1 GPU | 11-07 | 7.4 | 2.9658 |  |
| [`dmgz7t9j`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/dmgz7t9j) | `parity_full_df2` | h12 dense | D-F2, first try | 2⁻⁸ | entropy, 1 GPU | 11-07 | 0.0 | — | stopped at step 10 of 3,815; requeued as `d1m3dhvk` |
| [`d1m3dhvk`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/d1m3dhvk) | `parity_full_df2` | h12 dense | D-F2: dense, fp32 attention | 2⁻⁸ | entropy, 1 GPU | 11-07 | 7.4 | 3.0137 |  |
| [`ke0qz3b7`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/ke0qz3b7) | `parity_full_df3` | h12 dense | D-F3, first try | 2⁻⁸ | entropy, 1 GPU | 11-07 | 0.0 | — | stopped at step 1 of 3,815; requeued as `nykk0dd9` |
| [`nykk0dd9`](https://wandb.ai/ideas_cv/nano-ame-parity/runs/nykk0dd9) | `parity_full_df3` | h12 dense | D-F3: dense, fp32 attention | 2⁻⁸ | entropy, 1 GPU | 11-07 | 7.4 | 3.0312 |  |

<a id="e8"></a>

## 8. Bank gates, stage 1

- **Question:** Do gates on the banks' share of an attention score help, with the banks at σ = 0.01?
- **Outcome:** h12: ST, B2 and B3 tie for best, 0.09–0.11 below production (`doi36p8k`); B1 is last, +0.017. h16: ST leads, −0.108. Stage 2 traced the gain to the σ = 0.01 init. No gate was kept: ST, which at h16 still adds −0.048 beyond the init (settle run 2), was rejected on 2026-11-21 because it makes scores depend on more than ids and distance.
- **Era A.** AME S2-PS at 2⁻⁸, banks at the base LR.
- **Record:** [ame_bank_gates_report.md](archive/ame_bank_gates_report.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`621sjn71`](https://wandb.ai/ideas_cv/nano-ame/runs/621sjn71) | `bank_gates_b1` | h12 AME | B1 confidence gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-07 | 4.3 | 3.1406 |  |
| [`kgk0prvf`](https://wandb.ai/ideas_cv/nano-ame/runs/kgk0prvf) | `bank_gates_b2` | h12 AME | B2 context gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-07 | 4.3 | 3.0352 |  |
| [`5w6p64bv`](https://wandb.ai/ideas_cv/nano-ame/runs/5w6p64bv) | `bank_gates_b3` | h12 AME | B3 backoff gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-07 | 4.2 | 3.0361 |  |
| [`l54pyyqp`](https://wandb.ai/ideas_cv/nano-ame/runs/l54pyyqp) | `bank_gates_stem` | h12 AME | ST stem gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-07 | 4.3 | 3.0186 |  |
| [`h85djd57`](https://wandb.ai/ideas_cv/nano-ame/runs/h85djd57) | `bank_gates_h16_b1` | h16 AME | B1 confidence gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-07 | 15.5 | 2.8457 |  |
| [`jwirkswo`](https://wandb.ai/ideas_cv/nano-ame/runs/jwirkswo) | `bank_gates_h16_b2` | h16 AME | B2 context gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-07 | 15.2 | 2.8203 |  |
| [`3yc7haqu`](https://wandb.ai/ideas_cv/nano-ame/runs/3yc7haqu) | `bank_gates_h16_b3` | h16 AME | B3 backoff gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-07 | 15.0 | 2.8105 | spike episode around steps 390–408 |
| [`ug8g2i2x`](https://wandb.ai/ideas_cv/nano-ame/runs/ug8g2i2x) | `bank_gates_h16_stem` | h16 AME | ST stem gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-07 | 15.6 | 2.7520 |  |

<a id="e9"></a>

## 9. AME banks at 4× the LR

- **Question:** Do the banks want a higher LR than the rest of the model?
- **Outcome:** Yes: banks at 4× the LR gain −0.031 (h12) and −0.028 (h16). `bank_lr_ratio` 4 has been in the standard AME since v1 (2026-11-22).
- **Era A.** AME S2-PS at 2⁻⁸, σ = 1. Step counts by the formula of the time: 3,812 and 7,625.
- **Record:** [ame_improve_runs_report.md](archive/ame_improve_runs_report.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`y5ogvt3k`](https://wandb.ai/ideas_cv/nano-ame/runs/y5ogvt3k) | `ai_h12_ps_bank4_lr8` | h12 AME | S2-PS, banks at 4× the LR | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 11-07 | 4.2 | 3.0938 |  |
| [`hn1qal9z`](https://wandb.ai/ideas_cv/nano-ame/runs/hn1qal9z) | `ai_h16_ps_bank4_lr8` | h16 AME | S2-PS, banks at 4× the LR | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 11-07 | 15.0 | 2.8311 |  |

<a id="e10"></a>

## 10. Bank gates, stage 2: the init or the gate?

- **Question:** Is stage 1's gain the gates' or the σ = 0.01 init's?
- **Outcome:** The init's: σ = 0.01 with no gate gains −0.0895 against σ = 1 (`doi36p8k`), all of stage 1's gain. Every gate rejected.
- **Era A.** AME S2-PS at 2⁻⁸, banks at the base LR.
- **Record:** [ame_bank_gates_stage2_report.md](archive/ame_bank_gates_stage2_report.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`kf4q4t4s`](https://wandb.ai/ideas_cv/nano-ame/runs/kf4q4t4s) | `bank_gates_stage2_none_std001` | h12 AME | no gate, σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-08 | 4.3 | 3.0352 |  |
| [`1dmp8l8w`](https://wandb.ai/ideas_cv/nano-ame/runs/1dmp8l8w) | `bank_gates_stage2_b1_std1` | h12 AME | B1 confidence gate, σ = 1 | 2⁻⁸ | LEM, 1 GPU | 11-08 | 4.4 | 3.2100 |  |
| [`5hzd2fte`](https://wandb.ai/ideas_cv/nano-ame/runs/5hzd2fte) | `bank_gates_stage2_b3_std1` | h12 AME | B3 backoff gate, σ = 1 | 2⁻⁸ | LEM, 1 GPU | 11-08 | 4.3 | 3.1182 |  |
| [`jc9flzsz`](https://wandb.ai/ideas_cv/nano-ame/runs/jc9flzsz) | `bank_gates_stage2_b1open_std001` | h12 AME | B1 confidence gate, σ = 0.01, trust starts at 0.95 | 2⁻⁸ | LEM, 1 GPU | 11-08 | 4.4 | 3.1084 |  |

<a id="e11"></a>

## 11. Init ablation: a new init bundle

- **Question:** Does a new init help (Xavier embedding without weight decay, Xavier head and banks, pkmf's √(0.1/fan_in) `Linear`s), and which part hurts?
- **Outcome:** The bundle lost at the references' LRs (paired gaps: dense h12 +1.271, AME h12 +0.014, dense h16 +0.213, AME h16 +0.032). With the old embedding back, AME tied (+0.012) and dense stayed +0.27 behind. AME's best LR then moved to 2⁻⁷, −0.0285 against the old init at its best, just beyond the tie band. pkmf-scale `Linear`s and head alone cost about +0.10 in both models. The bundle stayed rejected; its one gain, a small bank σ, reached the standard models as σ = 1e-4.
- **Era A.** Banks at the base LR.
- **Record:** [ame_init_exp.md](archive/ame_init_exp.md), [ame_init_embed_ablation.md](archive/ame_init_embed_ablation.md), [ame_init_pkmf_linears.md](archive/ame_init_pkmf_linears.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`355fr6rn`](https://wandb.ai/ideas_cv/nano-ame/runs/355fr6rn) | `ame_init_dense_h12` | h12 dense | dense (S1-D), new init bundle | 2⁻⁸ | LEM, 1 GPU | 11-08 | 3.7 | 4.2188 |  |
| [`3vpbp9oj`](https://wandb.ai/ideas_cv/nano-ame/runs/3vpbp9oj) | `ame_init_dense_h16` | h16 dense | dense (S1b-D), new init bundle | 2⁻⁹ | LEM, 1 GPU | 11-08 | 13.2 | 2.9365 |  |
| [`ycwqa7k9`](https://wandb.ai/ideas_cv/nano-ame/runs/ycwqa7k9) | `ame_init_ame_h12` | h12 AME | AME (S2-PS), new init bundle | 2⁻⁸ | LEM, 1 GPU | 11-08 | 4.2 | 3.1504 |  |
| [`3lgj6lxg`](https://wandb.ai/ideas_cv/nano-ame/runs/3lgj6lxg) | `ame_init_ame_h16` | h16 AME | AME (S2b-PS), new init bundle | 2⁻⁸ | LEM, 1 GPU | 11-08 | 15.0 | 2.9004 |  |
| [`l0vosr68`](https://wandb.ai/ideas_cv/nano-ame/runs/l0vosr68) | `ame_init_oldemb_dense_h12` | h12 dense | dense, the bundle with the old embedding | 2⁻⁸ | LEM, 1 GPU | 11-09 | 3.8 | 3.2324 | spike at steps 1,562–1,597 |
| [`ht7uhbe1`](https://wandb.ai/ideas_cv/nano-ame/runs/ht7uhbe1) | `ame_init_oldemb_ame_h12_n6` | h12 AME | AME, the bundle with the old embedding | 2⁻⁶ | entropy, 1 GPU | 11-10 | 3.8 | 3.1133 | spike at steps 746–770 |
| [`sho4z0q5`](https://wandb.ai/ideas_cv/nano-ame/runs/sho4z0q5) | `ame_init_oldemb_ame_h12_n7` | h12 AME | AME, the bundle with the old embedding | 2⁻⁷ | entropy, 1 GPU | 11-10 | 3.9 | 3.1084 |  |
| [`wbq7g4i8`](https://wandb.ai/ideas_cv/nano-ame/runs/wbq7g4i8) | `ame_init_oldemb_ame_h12` | h12 AME | AME, the bundle with the old embedding | 2⁻⁸ | LEM, 1 GPU | 11-09 | 4.2 | 3.1465 |  |
| [`s7r0rfv4`](https://wandb.ai/ideas_cv/nano-ame/runs/s7r0rfv4) | `ame_init_oldemb_ame_h12_n9` | h12 AME | AME, the bundle with the old embedding | 2⁻⁹ | entropy, 1 GPU | 11-10 | 3.9 | 3.1348 |  |
| [`4oj9ysgv`](https://wandb.ai/ideas_cv/nano-ame/runs/4oj9ysgv) | `ame_init_oldinit_embnowd_dense_h12` | h12 dense | dense, old init, embedding without weight decay | 2⁻⁸ | LEM, 1 GPU | 11-09 | 3.7 | 3.0186 |  |
| [`4d5yuylb`](https://wandb.ai/ideas_cv/nano-ame/runs/4d5yuylb) | `ame_init_oldinit_embnowd_ame_h12` | h12 AME | AME, old init, embedding without weight decay | 2⁻⁸ | LEM, 1 GPU | 11-09 | 4.3 | 3.1377 |  |
| [`6k0wn5s6`](https://wandb.ai/ideas_cv/nano-ame/runs/6k0wn5s6) | `ame_init_pkmflin_dense_h12` | h12 dense | dense, old init + pkmf-scale `Linear`s and head | 2⁻⁸ | entropy, 1 GPU | 11-10 | 3.3 | 3.0732 |  |
| [`x7tg7dpf`](https://wandb.ai/ideas_cv/nano-ame/runs/x7tg7dpf) | `ame_init_pkmflin_ame_h12` | h12 AME | AME (σ = 0.01, no gate), old init + pkmf-scale `Linear`s and head | 2⁻⁸ | entropy, 1 GPU | 11-10 | 3.8 | 3.1270 |  |

<a id="e12"></a>

## 12. Document mask

- **Question:** Does masking attention across the documents packed into a row help?
- **Outcome:** About −0.02 in both models (replicated on LEM: settle run 4), for +12% time per step. Rejected by Maciej on 2026-11-21: unmasked packing is valid training.
- **Era A.** AME banks at σ = 1 and the base LR.
- **Record:** [doc_mask_report.md](archive/doc_mask_report.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`28sjg3ii`](https://wandb.ai/ideas_cv/nano-ame/runs/28sjg3ii) | `dm_dense_h12_lr8` | h12 dense | dense (S1-D) + document mask, first try | 2⁻⁸ | entropy, 1 GPU | 11-10 | 0.1 | — | stopped at step 99 of 3,815; died at its first eval (InductorError); rerun `k3xx6w71` |
| [`k3xx6w71`](https://wandb.ai/ideas_cv/nano-ame/runs/k3xx6w71) | `dm_dense_h12_lr8` | h12 dense | dense (S1-D) + document mask | 2⁻⁸ | entropy, 1 GPU | 11-10 | 3.7 | 2.9639 |  |
| [`ts67c0g3`](https://wandb.ai/ideas_cv/nano-ame/runs/ts67c0g3) | `dm_ame_h12_ps_lr8` | h12 AME | AME (S2-PS) + document mask, first try | 2⁻⁸ | entropy, 1 GPU | 11-10 | 0.1 | — | stopped at step 99 of 3,815; died at its first eval (InductorError); rerun `j6wxx6h2` |
| [`j6wxx6h2`](https://wandb.ai/ideas_cv/nano-ame/runs/j6wxx6h2) | `dm_ame_h12_ps_lr8` | h12 AME | AME (S2-PS) + document mask | 2⁻⁸ | entropy, 1 GPU | 11-10 | 4.2 | 3.1084 |  |

<a id="e13"></a>

## 13. Bank σ grid: AME's bank init scale

- **Question:** Over which range of the banks' init scale σ does AME train well?
- **Outcome:** On a plateau from σ = 1e-5 to 0.0178: all ten σ there tie (−0.011 to +0.009 against σ = 0.01). Below it AME fails (1e-7 +0.064, 1e-8 +0.183, 1e-10 +0.442: the gradient clip bites on first-seen rows), and above it (0.0316 +0.070, 0.1 +0.080, σ = 1 +0.097). σ = 1e-4 chosen, mid-plateau: the code default under the QK-norm since 2026-11-25. σ = 1e-6 ran but was never scored.
- **Era A.** AME S2-PS, no gate, at 2⁻⁸, banks at the base LR. Names: `bank_sigma_m<100 × −log₁₀ σ>`.
- **Record:** [ame_bank_sigma_grid.md](archive/ame_bank_sigma_grid.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`f2418w3u`](https://wandb.ai/ideas_cv/nano-ame/runs/f2418w3u) | `bank_sigma_m1000` | h12 AME | σ = 1e-10 | 2⁻⁸ | LEM, 1 GPU | 11-17 | 4.2 | 3.4619 | 8 spike episodes, the first at steps 141–198 |
| [`n14uvt1n`](https://wandb.ai/ideas_cv/nano-ame/runs/n14uvt1n) | `bank_sigma_m800` | h12 AME | σ = 1e-8 | 2⁻⁸ | LEM, 1 GPU | 11-18 | 4.3 | 3.2178 | 5 spike episodes, the worst at steps 141–195; also settle run 3 |
| [`8p2c5mt3`](https://wandb.ai/ideas_cv/nano-ame/runs/8p2c5mt3) | `bank_sigma_m700` | h12 AME | σ = 1e-7 | 2⁻⁸ | LEM, 1 GPU | 11-17 | 4.2 | 3.1035 | 6 spike episodes, the first at steps 141–193 |
| [`fvyujh2k`](https://wandb.ai/ideas_cv/nano-ame/runs/fvyujh2k) | `bank_sigma_m600` | h12 AME | σ = 1e-6 | 2⁻⁸ | LEM, 1 GPU | 11-19 | 4.3 | 3.0498 | never scored in the grid's record |
| [`a6hsdnzs`](https://wandb.ai/ideas_cv/nano-ame/runs/a6hsdnzs) | `bank_sigma_m500` | h12 AME | σ = 1e-5 | 2⁻⁸ | LEM, 1 GPU | 11-15 | 4.4 | 3.0312 |  |
| [`fe0fadis`](https://wandb.ai/ideas_cv/nano-ame/runs/fe0fadis) | `bank_sigma_m475` | h12 AME | σ = 1.78e-5 | 2⁻⁸ | LEM, 1 GPU | 11-16 | 4.3 | 3.0400 |  |
| [`c6pciyfb`](https://wandb.ai/ideas_cv/nano-ame/runs/c6pciyfb) | `bank_sigma_m450` | h12 AME | σ = 3.16e-5 | 2⁻⁸ | LEM, 1 GPU | 11-15 | 4.4 | 3.0322 | the grid's measured best |
| [`nq8vkgvu`](https://wandb.ai/ideas_cv/nano-ame/runs/nq8vkgvu) | `bank_sigma_m425` | h12 AME | σ = 5.62e-5 | 2⁻⁸ | LEM, 1 GPU | 11-16 | 4.2 | 3.0371 |  |
| [`7te9jv9u`](https://wandb.ai/ideas_cv/nano-ame/runs/7te9jv9u) | `bank_sigma_m400` | h12 AME | σ = 1e-4 | 2⁻⁸ | LEM, 1 GPU | 11-14 | 4.4 | 3.0400 |  |
| [`we6gxton`](https://wandb.ai/ideas_cv/nano-ame/runs/we6gxton) | `bank_sigma_m350` | h12 AME | σ = 3.16e-4 | 2⁻⁸ | LEM, 1 GPU | 11-16 | 4.3 | 3.0361 |  |
| [`tas6ri7w`](https://wandb.ai/ideas_cv/nano-ame/runs/tas6ri7w) | `bank_sigma_m325` | h12 AME | σ = 5.62e-4 | 2⁻⁸ | LEM, 1 GPU | 11-16 | 4.2 | 3.0332 |  |
| [`sbr8nocc`](https://wandb.ai/ideas_cv/nano-ame/runs/sbr8nocc) | `bank_sigma_m300` | h12 AME | σ = 1e-3 | 2⁻⁸ | LEM, 1 GPU | 11-14 | 4.3 | 3.0498 | one spike episode, steps 234–256 |
| [`plabns2v`](https://wandb.ai/ideas_cv/nano-ame/runs/plabns2v) | `bank_sigma_m200` | h12 AME | σ = 0.01 | 2⁻⁸ | LEM, 1 GPU | 11-14 | 4.4 | 3.0430 |  |
| [`nlvvix9w`](https://wandb.ai/ideas_cv/nano-ame/runs/nlvvix9w) | `bank_sigma_m175` | h12 AME | σ = 0.0178 | 2⁻⁸ | LEM, 1 GPU | 11-16 | 4.3 | 3.0420 |  |
| [`bltgdoyf`](https://wandb.ai/ideas_cv/nano-ame/runs/bltgdoyf) | `bank_sigma_m150` | h12 AME | σ = 0.0316 | 2⁻⁸ | LEM, 1 GPU | 11-16 | 4.3 | 3.1084 | one spike episode, steps 498–530 |
| [`15vi3h23`](https://wandb.ai/ideas_cv/nano-ame/runs/15vi3h23) | `bank_sigma_m100` | h12 AME | σ = 0.1 | 2⁻⁸ | LEM, 1 GPU | 11-14 | 4.2 | 3.1133 | one spike episode, steps 620–657 |

<a id="e14"></a>

## 14. Settle runs: the standard-model digest's open items

- **Question:** The open items of the standard-model digest, one run each (item 3 is the σ grid's 1e-8 run).
- **Outcome:** (1) Banks at 4× on top of σ = 1e-4: −0.008, a tie. (2) σ = 0.01 at h16: −0.080; ST adds −0.048 beyond it. (4) The document mask's gain replicates on LEM (−0.018 AME, −0.022 dense). (5) Dense: the KV shift carries the gain (−0.022), QK-norm is a tie (+0.013), both together −0.027. (6) Dense h16 at 2⁻⁸ never recovered from its spikes (+0.754): 2⁻⁹ is its best LR.
- **Era A.** Banks at the base LR unless the row says otherwise.
- **Record:** [settle_runs_report.md](archive/settle_runs_report.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`zdmv3qci`](https://wandb.ai/ideas_cv/nano-ame/runs/zdmv3qci) | `ai_h12_ps_bank4_std1e4_lr8` | h12 AME | 1: AME S2-PS, σ = 1e-4, banks at 4× the LR | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 11-19 | 4.3 | 3.0312 | W&B `failed` after the last step; LEM file quota |
| [`eeaz5uy1`](https://wandb.ai/ideas_cv/nano-ame/runs/eeaz5uy1) | `bank_gates_h16_none_std001` | h16 AME | 2: AME S2b-PS, σ = 0.01, no gate | 2⁻⁸ | LEM, 1 GPU | 11-19 | 14.9 | 2.7959 | W&B `failed` after the last step; LEM file quota |
| [`h53srjtk`](https://wandb.ai/ideas_cv/nano-ame/runs/h53srjtk) | `dm_ame_h12_ps_lr8_rep` | h12 AME | 4: AME S2-PS + document mask, LEM replicate of `j6wxx6h2` | 2⁻⁸ | LEM, 1 GPU | 11-19 | 4.7 | 3.1084 | W&B `failed` after the last step; LEM file quota |
| [`igfkre78`](https://wandb.ai/ideas_cv/nano-ame/runs/igfkre78) | `dm_dense_h12_lr8_rep` | h12 dense | 4: dense S1-D + document mask, LEM replicate of `k3xx6w71` | 2⁻⁸ | LEM, 1 GPU | 11-19 | 4.1 | 2.9629 | W&B `failed` after the last step; LEM file quota |
| [`chne4w91`](https://wandb.ai/ideas_cv/nano-ame/runs/chne4w91) | `ai_dense_h12_qkn_shift_lr8` | h12 dense | 5: dense S1-D + QK-norm + KV shift | 2⁻⁸ | LEM, 1 GPU | 11-19 | 3.9 | 2.9561 | W&B `failed` after the last step; LEM file quota |
| [`8lqp6pk3`](https://wandb.ai/ideas_cv/nano-ame/runs/8lqp6pk3) | `ai_dense_h12_qkn_lr8` | h12 dense | 5: dense S1-D + QK-norm | 2⁻⁸ | LEM, 1 GPU | 11-20 | 3.8 | 2.9941 | spike episode at steps 468–478 |
| [`aak55dd1`](https://wandb.ai/ideas_cv/nano-ame/runs/aak55dd1) | `ai_dense_h12_shift_lr8` | h12 dense | 5: dense S1-D + KV shift | 2⁻⁸ | LEM, 1 GPU | 11-20 | 3.8 | 2.9629 |  |
| [`ezzyvpn8`](https://wandb.ai/ideas_cv/nano-ame/runs/ezzyvpn8) | `s1b_d_h16_lr8` | h16 dense | 6: dense S1b-D one LR step up | 2⁻⁸ | LEM, 1 GPU | 11-19 | 13.2 | 3.4346 | W&B `failed` after the last step; 102 spike steps from step 271 on, never recovered; LEM file quota |

<a id="e15"></a>

## 15. Standard models v1: the reproduction before the merge

- **Question:** Do the new `configs/standard/` reproduce the settle runs they were built from?
- **Outcome:** Dense did (+0.0075 against `chne4w91`). AME spiked at steps 330–360 and failed (+0.077 against `zdmv3qci`); its rerun on entropy tied (+0.0017). Merged into `ame_main` as `7597f382` on 2026-11-22.
- **Era A.** Recipe v1: AME is settle run 1 (S2-PS, σ = 1e-4, banks at 4× the LR), dense is settle run 5's QK-norm + KV shift.
- **Record:** [standard_models_report.md](archive/standard_models_report.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`q2yrtd9t`](https://wandb.ai/ideas_cv/nano-ame/runs/q2yrtd9t) | `std_dense_h12_lr8` | h12 dense | dense v1 | 2⁻⁸ | LEM, 1 GPU | 11-21 | 3.9 | 2.9629 | +0.0075 against `chne4w91` |
| [`zs1bceoy`](https://wandb.ai/ideas_cv/nano-ame/runs/zs1bceoy) | `std_ame_h12_lr8` | h12 AME | AME v1 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 11-21 | 4.2 | 3.1035 | spike at steps 330–360; +0.077 against `zdmv3qci` |
| [`6yx46ng1`](https://wandb.ai/ideas_cv/nano-ame/runs/6yx46ng1) | `std_ame_h12_lr8_rerun` | h12 AME | AME v1, rerun on entropy | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-22 | 3.8 | 3.0312 | +0.0017 against `zdmv3qci` |

<a id="e16"></a>

## 16. Standard v2: each model part inits from its own seed (U11)

- **Question:** Does recipe v2 (per-part init seeds, 2026-11-25) change the result?
- **Outcome:** No, v2 ties v1: last-500 paired gap dense +0.0071, AME +0.0039.
- **Era B.** Recipe v2.
- **Record:** [review_upgrades.md](review_upgrades.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`p15ixjnf`](https://wandb.ai/ideas_cv/nano-ame/runs/p15ixjnf) | `std_dense_h12_lr8_v2` | h12 dense | dense v2 | 2⁻⁸ | entropy, 1 GPU | 11-26 | 3.5 | 2.9639 |  |
| [`4fknyjba`](https://wandb.ai/ideas_cv/nano-ame/runs/4fknyjba) | `std_ame_h12_lr8_v2` | h12 AME | AME v2 | 2⁻⁸ (banks 2⁻⁶) | entropy, 1 GPU | 11-26 | 3.8 | 3.0352 |  |

<a id="e17"></a>

## 17. Standard baselines: AME v4 against dense v3

- **Question:** AME against dense at every size, at the tuned LRs; and 1 GPU against 4.
- **Outcome:** AME trails dense at every size: +0.070 (h12), +0.032 (h16; +0.033 on 4 GPUs), +0.047 (h20, against the dense run that did not spike). 1 GPU against 4 ties in all four pairs, within 0.003. Dense h20 at 2⁻⁹ spiked early in 2 of its 3 runs.
- **Era C.** Dense v3: GQA with RoPE, QK-norm and the KV shift. AME v4: banks with ALiBi, the KV shift and a sink, σ = 1e-4 at 4× the LR, the feed-forward widened by dmodel/3 to match dense's active parameters.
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

<a id="e18"></a>

## 18. Attention gates A: the screen at h12

- **Question:** Which gate helps AME: A on the heads' read before `W_O` (headwise or elementwise), B on the attention output, or both; sigmoid or SiLU?
- **Outcome:** `Aelem_sig` is the only win (−0.029); four ties; three losses, each a blow-up (`Ahead_sig`, `Ahead_silu`, `B_silu`).
- **Era C.** `dff` re-matched so every arm keeps dense's active parameters.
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

<a id="e19"></a>

## 19. Attention gates B: the screen at h16

- **Question:** The same nine arms at h16.
- **Outcome:** `Aelem_sig` (−0.035) and `AelemB_sig` (−0.027) win; four ties; both SiLU-on-B arms blew up. Maciej chose `Aelem_sig` on 2026-12-01: the standard AME since 2026-12-07 (recipe v5, PR #207).
- **Era C.** As the h12 screen.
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

<a id="e20"></a>

## 20. Attention gates C: the blown-up arms one LR step lower

- **Question:** Do the five arms that blew up train at 2⁻⁹?
- **Outcome:** None blew up; against the control, 1 tie and 4 losses. The four SiLU runs end where their blown-up runs ended.
- **Era C.** As the screens.
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`4tapp9cq`](https://wandb.ai/ideas_cv/nano-ame/runs/4tapp9cq) | `gate_h12_Ahead_sig_lr9` | h12 AME | AME v4 + `Ahead_sig`, `dff` 3328 | 2⁻⁹ (banks 2⁻⁷) | entropy, 1 GPU | 11-30 | 4.0 | 3.1680 | `to1rtqyu` one LR step lower |
| [`wocvbgad`](https://wandb.ai/ideas_cv/nano-ame/runs/wocvbgad) | `gate_h12_Ahead_silu_lr9` | h12 AME | AME v4 + `Ahead_silu`, `dff` 3328 | 2⁻⁹ (banks 2⁻⁷) | entropy, 1 GPU | 11-30 | 4.0 | 3.1846 | `v1p7ci03` one LR step lower |
| [`fer8n66g`](https://wandb.ai/ideas_cv/nano-ame/runs/fer8n66g) | `gate_h12_B_silu_lr9` | h12 AME | AME v4 + `B_silu`, `dff` 3072 | 2⁻⁹ (banks 2⁻⁷) | entropy, 1 GPU | 11-30 | 3.9 | 3.2197 | `1dtc1vj0` one LR step lower |
| [`9bwy5oaa`](https://wandb.ai/ideas_cv/nano-ame/runs/9bwy5oaa) | `gate_h16_B_silu_lr9` | h16 AME | AME v4 + `B_silu`, `dff` 4096 | 2⁻⁹ (banks 2⁻⁷) | entropy, 4 GPUs | 11-30 | 4.0 | 2.9453 | `btcsw2np` one LR step lower |
| [`fxrmm486`](https://wandb.ai/ideas_cv/nano-ame/runs/fxrmm486) | `gate_h16_AelemB_silu_lr9` | h16 AME | AME v4 + `AelemB_silu`, `dff` 3744 | 2⁻⁹ (banks 2⁻⁷) | entropy, 4 GPUs | 11-30 | 4.1 | 2.9404 | `pnmu6ro2` one LR step lower |

<a id="e21"></a>

## 21. Attention gates D: the LR of the gated AME

- **Question:** Does the gated AME want another LR than 2⁻⁸?
- **Outcome:** No, 2⁻⁸ stays best. h12: 2⁻⁷ +0.020 and 2⁻⁹ +0.044 (both timed out, judged on their last 500 steps). h16: 2⁻⁷ +0.035, 2⁻⁹ +0.076 (blew up).
- **Era C.** As the screens.
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`w2rs12pi`](https://wandb.ai/ideas_cv/nano-ame/runs/w2rs12pi) | `gate_ame_h12_Aelem_sig_lr7_v4` | h12 AME | AME v4 + `Aelem_sig`, `dff` 3072 | 2⁻⁷ (banks 2⁻⁵) | LEM, 1 GPU | 12-03 | 7.0 | — | stopped at step 3,559 of 3,815; Slurm TIMEOUT; judged on steps 3,060–3,559 |
| [`cdjiw2xs`](https://wandb.ai/ideas_cv/nano-ame/runs/cdjiw2xs) | `gate_ame_h12_Aelem_sig_lr9_v4` | h12 AME | AME v4 + `Aelem_sig`, `dff` 3072 | 2⁻⁹ (banks 2⁻⁷) | LEM, 1 GPU | 12-03 | 7.0 | — | stopped at step 3,578 of 3,815; Slurm TIMEOUT; judged on steps 3,079–3,578 |
| [`gyfu6879`](https://wandb.ai/ideas_cv/nano-ame/runs/gyfu6879) | `gate_h16_Aelem_sig_lr7` | h16 AME | AME v4 + `Aelem_sig`, `dff` 4096 | 2⁻⁷ (banks 2⁻⁵) | entropy, 4 GPUs | 12-04 | 4.0 | 2.8848 |  |
| [`763tfgy7`](https://wandb.ai/ideas_cv/nano-ame/runs/763tfgy7) | `gate_ame_h16_Aelem_sig_lr9_v4_4gpu_helios` | h16 AME | AME v4 + `Aelem_sig`, `dff` 4096 | 2⁻⁹ (banks 2⁻⁷) | Helios, 4 GPUs | 12-03 | 6.0 | 2.9268 | W&B `crashed` after the last step; blew up at step 148 |

<a id="e22"></a>

## 22. Attention gates E: the same gate on dense

- **Question:** Does `Aelem_sig` help dense too, its `dff` matched?
- **Outcome:** No. At the standard LRs it ties the ungated model (−0.006 h12, −0.003 h16). The gated dense model's best LR is 2⁻⁷ at both sizes, where it ties ungated dense too (−0.018, −0.0145; section F). 2⁻⁶ blew up at both sizes. Dense stays ungated; the gate is an option.
- **Era C.** Dense v3 + the gate.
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

<a id="e23"></a>

## 23. Attention gates F: ungated dense at the gated model's LRs

- **Question:** The ungated twins of section E's LRs (Maciej, 2026-12-05).
- **Outcome:** Dense's best LR is 2⁻⁷ at h12 and h16, with the gate or without. The standard dense LRs (2⁻⁸ at h12, 2⁻⁹ at h16) trail it by 0.020 and 0.044. 2⁻⁶ blew up at h16.
- **Era C.** Dense v3. Its runs at the standard LRs are in section 17: `m8iemgcw` (h12) and `l8anei0x` (h16).
- **Record:** [ame_attention_gate.md](ame_attention_gate.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`1wz6e9kc`](https://wandb.ai/ideas_cv/nano-ame/runs/1wz6e9kc) | `std_dense_h12_lr6_v3` | h12 dense | dense v3, no gate | 2⁻⁶ | LEM, 1 GPU | 12-06 | 3.8 | 3.0713 |  |
| [`pc13v40d`](https://wandb.ai/ideas_cv/nano-ame/runs/pc13v40d) | `std_dense_h12_lr7_v3` | h12 dense | dense v3, no gate | 2⁻⁷ | LEM, 1 GPU | 12-06 | 4.0 | 3.0430 | lm-eval scores in W&B |
| [`u2ps18mb`](https://wandb.ai/ideas_cv/nano-ame/runs/u2ps18mb) | `std_dense_h16_lr6_v3_4gpu_entropy` | h16 dense | dense v3, no gate | 2⁻⁶ | entropy, 4 GPUs | 12-06 | 3.2 | 2.8809 | blew up (loss 9.5 at step 1,399) |
| [`ykvdysy0`](https://wandb.ai/ideas_cv/nano-ame/runs/ykvdysy0) | `std_dense_h16_lr7_v3_4gpu_entropy` | h16 dense | dense v3, no gate | 2⁻⁷ | entropy, 4 GPUs | 12-06 | 3.2 | 2.7959 | lm-eval scores in W&B |
| [`aomp869g`](https://wandb.ai/ideas_cv/nano-ame/runs/aomp869g) | `std_dense_h16_lr8_v3_4gpu_entropy` | h16 dense | dense v3, no gate | 2⁻⁸ | entropy, 4 GPUs | 12-06 | 3.2 | 2.8350 |  |

<a id="e24"></a>

## 24. AME KV-cache variants: half of dense's cache

- **Question:** Can AME cache half of what dense caches? Branch `ame_kv`, not merged.
- **Outcome:** Half the cache costs about 0.02: `gqa` +0.017 and `gqka` +0.018 on average against AME v5; only `gqka` at h12 (+0.029) is outside the tie band. Separate keys (`gqka`) buy nothing over `gqa`.
- **Era C.** AME v5 (`Aelem_sig`) with H/2 value heads; `dff` re-matched. References: `f61hxi18` and `apwaw6a9` (sections 18 and 19).
- **Record:** [ame_implementation.md](ame_implementation.md)

| Run | W&B name | Model | Variant | LR | Where | Start | Hours | `final_ce` | Notes |
|---|---|---|---|---|---|---|---:|---:|---|
| [`0tr5d8zk`](https://wandb.ai/ideas_cv/nano-ame/runs/0tr5d8zk) | `kv_ame_gqa_h12_lr8_v5` | h12 AME | `gqa`: keys and values grouped as dense's; `dff` 3200 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 12-16 | 4.7 | 3.1289 | spike at steps 280–283 |
| [`oqir5gzy`](https://wandb.ai/ideas_cv/nano-ame/runs/oqir5gzy) | `kv_ame_gqka_h12_lr8_v5` | h12 AME | `gqka`: values grouped, a key per query head; `dff` 3200 | 2⁻⁸ (banks 2⁻⁶) | LEM, 1 GPU | 12-16 | 4.8 | 3.1465 |  |
| [`8qox0xs1`](https://wandb.ai/ideas_cv/nano-ame/runs/8qox0xs1) | `kv_ame_gqa_h16_lr8_v5_4gpu` | h16 AME | `gqa`: keys and values grouped as dense's; `dff` 4256 | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 12-16 | 4.3 | 2.8750 |  |
| [`v9310pxn`](https://wandb.ai/ideas_cv/nano-ame/runs/v9310pxn) | `kv_ame_gqka_h16_lr8_v5_4gpu` | h16 AME | `gqka`: values grouped, a key per query head; `dff` 4256 | 2⁻⁸ (banks 2⁻⁶) | LEM, 4 GPUs | 12-16 | 4.5 | 2.8594 |  |

<a id="e25"></a>

## 25. AME bank width: the length of the query and key vectors

- **Question:** How much does the banks' size move the loss? Branch `ame_bank_width`, not merged.
- **Outcome:** Four times the width (256) gains −0.019 (h12) and −0.023 (h16) against 64, for about twice the training time. Twice the width ties; half costs 0.013–0.016.
- **Era C.** AME v5 (`Aelem_sig`), `dff` unchanged, the LR not re-tuned for the width. Width 64 is `f61hxi18` and `apwaw6a9` (sections 18 and 19).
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
