# Evaluating a trained model

**Status: established (2026-12-19).** The numbers a trained model has, how to get more of them,
how to read them, and how to load the model for an analysis of your own. For researchers and
agents alike. This page is the map; each section names the doc with the details.

## What a finished run already has

| What | Where | What it is |
|---|---|---|
| `steps/final_ce` | the run's W&B summary | The held-out loss after training, on the first 8,192 sequences of the held-out set at the run's `sequence_length` (`final_eval` in [src/core/trainer.py](../../src/core/trainer.py)). **The number that decides** |
| `steps/eval/loss` | W&B, every 100 steps | 10 held-out batches: a curve, not a result |
| `steps/train/loss` | W&B, every step | What the paired gap reads |
| Eight downstream scores, `lambada_openai/0` … `sciq/5` | the run's W&B summary | Scored by the job itself after training, in runs of [configs/standard/](../../configs/standard/) since 2026-12-16 |
| The export | `<exp dir>/export/<job id>/<task id>/step_<s>/` on the cluster | The plain model in fp32, which all analysis code reads. Written at the end of training by runs of `configs/standard/` since 2026-12-15 |
| `downstream/` | inside the export | lm-eval's whole result per task, and every question's answer |

- `<exp dir>` is the run's clone in the cluster's cemetery, named `<run name>_<date>_<time>`. On LEM
  that is `/lustre/pd03/plgrid/plgllmefficont3/nano/<cluster user>/llmrandom_cemetery/`.
- The AME and dense runs log to the W&B project `ideas_cv/nano-ame`.
- Every full training since 2026-11-27, with its W&B link, recipe and `final_ce`:
  [full_training_runs.md](../notes/full_training_runs.md). The standard baselines:
  [standard_baselines_report.md](../notes/standard_baselines_report.md).

## Comparing two runs

The rules and their evidence are in [comparing-runs.md](comparing-runs.md). The ones that matter
most:

- **Runs that pair** see the same batches at the same step from the same initial weights; the
  recipe table there says which do. Judge them by the *paired gap*: the mean difference of
  `steps/train/loss` over the last 500 steps (`scripts/paired_gap.py`, on branch
  `bank_sigma_grid` only).
- **Otherwise by `final_ce`.** It is rounded through bf16: ±0.008 per run, ±0.016 on a difference.
  `scripts/eval_holdout.py` gives the unrounded number ([below](#a-precise-held-out-loss)).
- **A tie:** for AME at h12, a difference under 0.022. Dense has no measured band; read its gaps
  with the loss curves, since a loss spike explains most of them.
- **Only on one held-out set and one `sequence_length`.** Runs before 2026-11-27 were scored on
  another held-out set and read 0.12–0.13 lower for the same model
  ([full_training_runs_old.md](../notes/full_training_runs_old.md)).
- **Paper numbers come from one cluster.**

## Downstream tasks

Standard benchmarks through EleutherAI's lm-eval. Everything about them, with the first results,
is in [downstream_tasks.md](../notes/downstream_tasks.md).

- **After training:** a run of `configs/standard/` scores itself on eight tasks as its job's last
  step (`downstream.tasks: fast`): `lambada_openai/0`, `hellaswag/0`, `arc_easy/0`, `piqa/0`,
  `sciq/0`, `blimp/0`, `arc_easy/5` and `sciq/5`. The number after the slash is how many solved
  examples come before each question. It takes about 3.5 minutes at h12; `downstream.tasks: null`
  turns it off. The twins of the standard configs in `configs/ame_kv/` and `configs/ame_bank_width/`
  do the same since they were merged (2026-12-19); their runs of 2026-12-16 and 12-17 did not, so
  score those on demand.
- **On demand:** any finished run, on all 18 tasks of the suite `full` or on chosen ones, by an
  evaluation job ([next section](#scoring-finished-runs)).
- **What they can show:** a weakness the loss does not show, such as AME's 12 points behind dense on
  LAMBADA. Not the order of two close runs: in loss, two runs must differ by about 0.10 nats before
  even the best task tells them apart, and our methods differ by 0.02–0.07. `final_ce` stays the
  judge.

## Scoring finished runs

An evaluation job ([configs/downstream/evaluate.yaml](../../configs/downstream/evaluate.yaml))
takes one GPU, trains nothing and goes through the runs it is given one after another. For each it
finds the final checkpoint, makes the export if there is none, scores it, writes the numbers into
that run's own W&B record and the files into its export.

| Setting | Meaning |
|---|---|
| `'downstream.models=[ideas_cv/nano-ame/<run id>,…]'` | The runs: W&B paths or URLs, or full paths of exports or checkpoints on the cluster |
| `--config-name evaluate` or `evaluate_entropy` | For runs trained on LEM or on entropy |
| `downstream.tasks=fast` | The eight tasks of the automatic list. The default is `full`, all 18: about 7 minutes per model at h12, 10 at h20 |
| `'downstream.tasks=[lambada_openai/0,sciq/5]'` | Chosen tasks |
| `downstream.overwrite=true` | Score again. Otherwise a task that already has a result is skipped |

- **Run it on the cluster that trained the model:** the checkpoint is only there. There is no
  config for helios yet.
- **The run must have saved its final checkpoint.** Runs of `configs/standard/`,
  `configs/ame_kv/`, `configs/ame_bank_width/`, `configs/ame_gate/`, `configs/bank_gates/` and
  `configs/stage_*` do. The speed tests (`configs/ame/`, `configs/ame_tests/`, `configs/mfu_audit/`)
  do not.
- **The code you submit builds the model.** A run with model options that exist only on a branch,
  such as GDN-2 on `gdn2_baseline`, is scored from that branch, which needs the evaluator (on
  `ame_main` since 2026-12-16). A model that does not load is reported, and the job goes on with the
  next one.
- **It writes into the run's folder**, which must be yours or writable for you.
- **The limit is 4 hours a job.** A job that ran out of time goes on where it stopped when its
  `exp.job` is submitted again.

### Submitting without leaving your W&B key on the cluster

`python run_exp.py --config-path configs/downstream --config-name evaluate '<models>'` submits in
one step, but it copies `WANDB_API_KEY` into the clone's `exp.job`, which every LEM user can read
(the cemetery is mode 755). Agents always submit in two halves instead, and so should anyone who
wants their key off a shared disk.

**1. Locally,** from the root of a clean clone of `ame_main` (`run_exp.py` pushes untracked files
too), with the repo's Python. This runs `run_exp.py`'s own steps up to the push of the cemetery
branch, with the secrets unset, so `exp.job` exports none:

```bash
env -u WANDB_API_KEY -u HF_TOKEN python - --config-path "$PWD/configs/downstream" \
  --config-name evaluate 'downstream.models=[ideas_cv/nano-ame/<run id>]' <<'EOF'
import sys
import run_exp

push = run_exp.version_code

def push_and_stop(**kwargs):
    print("cemetery branch:", push(**kwargs))
    raise SystemExit(0)

run_exp.version_code = push_and_stop
sys.argv[0] = "run_exp.py"
run_exp.submit_experiment()
EOF
```

**2. On the cluster,** clone that branch and submit with the key read from stdin, so that it is in
no file and no argument list. `B` is the branch printed above; `H` and `C` are for LEM:

```bash
H=lem; C='/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery'  # entropy: H=entropy; C='~/llmrandom_cemetery'
ssh $H "cd $C && git clone -q --depth 1 -b $B git@github.com:llm-random/llm-random-cemetery.git $B"
printf '%s\n' "$WANDB_API_KEY" | ssh $H "IFS= read -r WANDB_API_KEY; export WANDB_API_KEY; cd $C/$B && sbatch exp.job </dev/null"
```

`C` is in single quotes so that the cluster fills in its own `$USER`. The job's log is
`slurm-<job id>_0.out` in the clone.

## The model itself

`load_export` ([src/core/export.py](../../src/core/export.py)) is the one way analysis code should
get a trained model:

```python
import torch
from transformers import AutoTokenizer
from src.core.export import load_export

loaded = load_export("<export folder>", device="cuda", numerics="fp32")  # or "as_trained"
tokenizer = AutoTokenizer.from_pretrained(loaded.meta["tokenizer"])  # EleutherAI/gpt-neox-20b
ids = torch.tensor([tokenizer.encode("The capital of France is")], device="cuda")
with torch.no_grad(), loaded.forward_context():
    logits = loaded.model(ids)  # (batch, tokens, vocabulary)
```

- **`numerics`:** `"as_trained"`, the default, computes as the run did: under bf16 autocast, or
  with bf16 weights for an FSDP2 run. `"fp32"` is the reference.
- **AME:** on a GPU its attention runs on flex, which compiles once per input shape. For inputs of
  many shapes, set `module.backend = "reference"` on every `AMEAttention` (`src/core/ame.py`), as
  the downstream evaluator does. Both compute the same function.
- **Loading is strict.** If today's code no longer builds the run's model, it fails instead of
  loading something else. Then use the code the run trained with: `code_commit` in the export's
  `meta.json`, or the run's cemetery branch.
- **A run with no export:** `python scripts/convert_checkpoint.py --checkpoint
  <exp dir>/checkpoint/<job id>/<task id>/step_<s> --wandb ideas_cv/nano-ame/<run id>`, with the key
  in the environment. On LEM run it in a job: the login node stops any process that uses over 1 GB.
- The format, the loader and the converter in full:
  [ame_inference_plan.md](../notes/ame_inference_plan.md#format-1-the-export).

## A precise held-out loss

`python scripts/eval_holdout.py --export <export>` scores an export on the run's own held-out
samples. Run it on the cluster that trained the run, since it reads the data from where the run
did (`--eval-path` otherwise). An h12 model took 3 minutes on one H100. It prints two numbers:

- **`final_ce_as_logged`**, the trainer's arithmetic replayed. It equals the logged `final_ce`
  bitwise for 1-GPU runs, and was within 0.001 for an FSDP2 run on 4 GPUs: the check that an export
  is the trained model.
- **`holdout_ce`**, the plain mean over tokens in float64, from fp32 logits: the better number for
  comparing models.

The older common evaluator, `score` in [parity_numerics.py](../scripts/parity_numerics.py), scored
the bank-gate studies from checkpoints. It cannot score FSDP2 runs.

## AME-only analyses

| Script | What it gives | What it reads |
|---|---|---|
| [bank_gates_eval.py](../scripts/bank_gates_eval.py) | Loss and attention statistics per bucket of how often a token was trained on | A final checkpoint and its `token_counts.pt`, which runs of `configs/standard/` keep. Built on `parity_numerics.py`, so not for FSDP2 runs |
| [ame_ckpt_readouts.py](../scripts/ame_ckpt_readouts.py) | τ, the attention horizons and the shift coefficients, per layer | A final checkpoint, single-file or FSDP2. For runs that logged no readouts (Stage 2c); runs since 2026-11-22 log them to W&B as `steps/eval/<layer>/…` |

## Not built yet

Planned in [ame_inference_plan.md](../notes/ame_inference_plan.md#later-the-evaluation-phases),
all reading exports: the held-out loss split by token frequency, by position and by whether the
token could be copied from earlier in the context; recall probes; loss and passkey retrieval from
2k to 32k tokens; decoding speed. Nothing here measures generated text: every score is a
log-likelihood.

## Rules for agents

- **The W&B key stays in the environment:** never in an argument list, a file or a commit. Submit
  in [two halves](#submitting-without-leaving-your-wb-key-on-the-cluster).
- **Never write to a W&B run that is still going.** The evaluator waits until a run has ended; any
  other script must too.
- **Score again only when asked** (`downstream.overwrite=true`). It costs GPU time, and a score can
  move by a question or two.
- **The main checkout is shared with other sessions.** Submit from a clone of your own, and never
  switch the main checkout's branch.
- **On LEM nothing heavy runs on the login node** (1 GB per user): converting and scoring go in
  jobs. Node r16-11 has a bad GPU; `evaluate.yaml` leaves it out.
- **A number in a doc carries its source:** the W&B run id, the job id or the export's path.
