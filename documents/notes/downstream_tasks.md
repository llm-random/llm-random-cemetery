# Downstream tasks

A trained model's scores on standard benchmarks, through EleutherAI's lm-eval. Code:
`src/core/downstream.py` (tasks, files, W&B, the command) and `src/core/lm_eval_model.py` (the model
as lm-eval sees it). Asked for by Maciej on 2026-12-15.

Status (2026-12-16): built and tested on branch `downstream_eval`, not merged into `ame_main` yet. The
baselines' scores are coming in: [first results](#first-results-ame-is-far-behind-dense-on-lambada).

There is one evaluator, started in two ways:

| | After training | On demand |
|---|---|---|
| What starts it | the last step of every `configs/standard` job | an evaluation job: `configs/downstream/evaluate.yaml` |
| What it scores | the run's own final export | any trained models you name |
| Tasks | `fast` (`downstream.tasks` in the config) | `full` by default |
| GPUs | one of the job's | one |

Each task leaves three things:

| | Where |
|---|---|
| One number | the summary of the model's own W&B run, under `<task>/<n-shot>`: `hellaswag/0`, `piqa/5` |
| lm-eval's whole result (JSON) | `<export>/downstream/<task>_<n>shot.json` |
| Every question's answer | `<export>/downstream/<task>_<n>shot_samples.jsonl.gz` |

`<export>` is the model's analysis copy, `<exp dir>/export/<job>/<task>/step_<s>/`
([format](ame_inference_plan.md#format-1-the-export)).

## Using it

Evaluate finished runs (one job, one GPU, the models in turn):

```
python run_exp.py --config-path configs/downstream --config-name evaluate \
  'downstream.models=[ideas_cv/nano-ame/b4jgmwco,ideas_cv/nano-ame/m8iemgcw]'
```

- A model is a W&B run (`entity/project/run_id`, or its URL), or the full path of an export or a
  checkpoint on the cluster. A run that has no export yet gets one first.
- The job has to run where the checkpoints are: `evaluate` is for LEM, `evaluate_entropy` for entropy.
  It writes beside the checkpoint, so the run's folder has to be yours or writable for you.
- `downstream.tasks=fast`, or a list: `'downstream.tasks=[hellaswag/0,piqa/5]'`.
- A task that already has a result is not scored again (`downstream.overwrite=true` does). So `full`
  after `fast` adds only the missing tasks, and a job that died goes on where it stopped when
  `exp.job` is submitted again.
- To use several GPUs, submit several jobs, each with its own models.

In a training config, `downstream.tasks: fast` scores the run after training, and `null` turns it off.
It needs `trainer.checkpoint.save.export_path`.

On a machine with the export, without a job:

```
python -m src.core.downstream --model <export> --tasks fast          # --no-wandb, --overwrite
python -m src.core.downstream --model <export> --tasks fast --limit 50   # a quick look; saves nothing
```

## The suites

Every task is made of log-likelihoods: the model gets a question and picks the answer it finds most
likely. Nothing is generated.

| Task | Asks for | Questions | Chance | Logged | `fast` | `full` |
|---|---|---|---|---|---|---|
| `hellaswag` | the likely next sentence, of 4 | 10,042 | 25% | `acc_norm` | 0 | 0, 5 |
| `arc_easy` | a school science answer, of 4 | 2,376 | 25% | `acc` | 0 | 0, 5 |
| `lambada_openai` | the last word of a passage | 5,153 | ~0% | `acc` | 0 | 0 |
| `piqa` | how to do an everyday thing, of 2 | 1,838 | 50% | `acc_norm` | 0 | 0, 5 |
| `sciq` | a science answer, with the text that holds it, of 4 | 1,000 | 25% | `acc` | 0 | 0, 5 |
| `blimp` | the grammatical sentence of a pair, over 67 phenomena | 67,000 | 50% | `acc` | 0 | 0 |
| `arc_challenge` | a harder school science answer, of 4 | 1,172 | 25% | `acc` | | 0, 5 |
| `openbookqa` | an elementary science answer, of 4 | 500 | 25% | `acc` | | 0, 5 |
| `social_iqa` | why somebody did something, of 3 | 1,954 | 33% | `acc` | | 0, 5 |
| `winogrande` | who or what a pronoun means, of 2 | 1,267 | 50% | `acc` | | 0, 5 |

(0 and 5 are n-shot: how many solved examples come before the question.)

- `fast` holds the tasks that tell models of our size apart best, plus BLiMP, the only one about
  grammar.
- `full` adds the rest of the usual set for small models, and 5-shot versions, where the model also has
  to use the examples in its context.
- `lambada_openai` has no 5-shot version in common use, and BLiMP has no examples to show.

### Which number

lm-eval gives up to four numbers per task; one is logged. For multiple choice there are two
accuracies: `acc` compares the answers' log-likelihoods, and `acc_norm` divides each by the answer's
length in bytes first. The better one for telling models apart was measured on the group's own runs:
30 dense pretraining runs of March–April 2026 (`pretraining-jm`) that logged these scores several times
during training. Within each run the score was regressed on the held-out loss, between 2.50 and 3.15.

| Task | Score gained per −0.1 nat of loss | Noise of one score (sd) | Loss gap that one pair of runs can show | The other accuracy's |
|---|---|---|---|---|
| `hellaswag` `acc_norm` | 2.77 pt | 0.69 pt | **0.10** | `acc` 0.11 |
| `arc_easy` `acc` | 2.42 | 0.84 | **0.14** | `acc_norm` 0.17 |
| `lambada` `acc` | 2.60 | 1.01 | **0.15** | perplexity 0.12 |
| `piqa` `acc_norm` | 1.47 | 0.59 | **0.16** | `acc` 0.20 |
| `sciq` `acc` | 2.00 | 1.12 | **0.22** | `acc_norm` 0.30 |
| `arc_challenge` `acc` | 1.40 | 0.86 | 0.25 | `acc_norm` 0.33 |
| `openbookqa` `acc` | 1.21 | 1.04 | 0.34 | `acc_norm` 0.55 |
| `social_iqa` `acc` | 0.59 | 0.58 | 0.39 | one accuracy only |
| `winogrande` `acc` | 0.36 | 1.07 | 1.19 | one accuracy only |
| Mean of the first five | 2.25 | 0.54 | **0.10** | |

- The fourth column is the loss difference at which two runs, one seed each, differ significantly in
  that score (5% level, 80% of the time).
- The runs used `lambada_standard`; the suites use `lambada_openai`, the version papers report.
  Accuracy is logged and not perplexity, so that every column reads the same way: higher is better.
- The PC paper reports `acc_norm` for ARC and OpenBookQA too. Both accuracies are in the JSON.

### What to expect

- **A downstream score is a blunt instrument here.** Our methods differ by 0.02–0.07 nats, and the best
  task needs 0.10 to show a difference between two runs. Equal scores do not mean equal models;
  `final_ce` stays the number that decides.
- **What it is for:** whether a method loses something that the loss does not show. That is a score off
  the line its loss predicts, not a score that is merely lower.
- Scores of the same 30 runs at a given held-out loss:

  | Held-out loss | hellaswag | arc_easy | lambada_standard | piqa | sciq | winogrande |
  |---|---|---|---|---|---|---|
  | 3.05 | 32.4% | 52.9% | 17.7% | 62.0% | 75.9% | 50.9% |
  | 2.85 | 37.7% | 57.4% | 22.0% | 64.8% | 80.0% | 51.6% |
  | 2.65 | 44.6% | 63.1% | 27.2% | 68.2% | 84.6% | 53.3% |

  WinoGrande stays at chance for models of this size.

## First results: AME is far behind dense on LAMBADA

The standard baselines (AME v4, dense v3; one run each). At h12, where all of `fast` is scored, AME keeps
up with dense on everything but LAMBADA and, by 2 points, BLiMP:

| h12 | loss | `hellaswag/0` | `arc_easy/0` | `lambada_openai/0` | `piqa/0` | `sciq/0` | `blimp/0` |
|---|---|---|---|---|---|---|---|
| AME `b4jgmwco` | 3.145 | 31.5% | 53.5% | **12.0%** | 63.5% | 75.7% | 76.4% |
| dense `m8iemgcw` | 3.066 | 31.4% | 54.0% | **22.6%** | 62.2% | 76.0% | 78.4% |

LAMBADA at every size. The last column is AME's distance from the line through the seven dense runs,
which gain 3.35 points per −0.1 nat of loss and scatter around it by 0.8:

| | Loss, AME / dense | AME | dense | Gap | What the loss gap explains | AME off the dense line |
|---|---|---|---|---|---|---|
| h12 | 3.145 / 3.066 | 12.0% | 22.6% | **−10.6** | −2.6 | −8.0 |
| h16 | 2.886 / 2.847 | 16.8% | 29.1% | **−12.3** | −1.3 | −11.8 |
| h16, 4 GPUs | 2.885 / 2.843 | 17.2% | 29.4% | **−12.2** | −1.4 | −11.5 |
| h20 | 2.691 / 2.655 | 23.5% | 36.3% | **−12.7** | −1.2 | −11.7 |
| h20, 4 GPUs | 2.693 / 2.641 | 23.4% | 38.0% | **−14.6** | −1.8 | −11.8 |

- AME h20 scores what dense h12 does, although its loss is 0.37 nats lower.
- Split by where the answer, the passage's last word, was seen before (h20, 1 GPU; the other pairs have
  the same pattern):

  | The answer | Questions | AME | dense | AME / dense |
  |---|---|---|---|---|
  | came earlier, after the same word as at the end | 1,127 | 53.9% | 68.7% | 0.78 |
  | came earlier, but after other words | 2,980 | 17.4% | 32.2% | 0.54 |
  | did not come earlier | 1,046 | 8.3% | 13.0% | 0.64 |

- **It does not come from how lm-eval asks.** lm-eval puts no end-of-text token before a passage, while in
  training one separates the documents. With it in front (h12, the first 1,000 questions) AME goes from
  9.3% to 8.6% and dense from 22.0% to 23.4%.
- **A likely reason, not proven:** an AME attention score depends only on the two token ids, the tokens
  right before them (the shift) and the distance. A head can look up what followed this word before. It
  cannot look for a word by what the passage is about, which is what most of LAMBADA asks for.

## How a model is scored

- **Only through its export**, the plain model with fp32 weights. The evaluator reads no training
  checkpoint; `src/core/export.py` converts one when a run has no export.
- **lm-eval does everything around the model:** prompts, tokens, examples, metrics. `ScoringLM` adds the
  batching and the forward pass.
- **Request rules are lm-eval's own:** an empty context (BLiMP) becomes the end-of-text token; a request
  longer than the model's input (2,048 tokens) loses its start, and the record counts those.
- **The padding cannot matter:** rows are padded on the right, where a causal model does not look. AME
  also reads token ids, and only of earlier positions.
- **AME runs on its reference kernel** here. Flex attention, its training kernel, compiles once per input
  shape, and here every batch has its own.

### Numerics

Weights and sums are fp32, matrix products on the GPU are TF32. Measured on the h12 baselines (`fast`,
87,409 questions each, one A100):

| | Time without BLiMP, AME / dense | Answers that differ from fp32's, AME / dense | Mean change of a log-likelihood |
|---|---|---|---|
| fp32 | 165 s / 138 s | – | – |
| **fp32 with TF32 products** | 89 s / 84 s | 8 / 24 | 0.002 |
| bf16, as the runs trained | 82 s / 78 s | 230 / 289 | 0.04 |

### Cost

- `fast` takes about 6 minutes at h12 on an A100, and 4 of them are BLiMP: not the GPU but lm-eval's
  own work on 67,000 sentence pairs, and 67 look-ups on the Hugging Face hub.
- `full` adds 6–7 minutes at h12, over half of them 5-shot HellaSwag.
- The first evaluation on a cluster also downloads the data.
- Memory is no concern: 12 GB at the most at h12.

## After training

`exp.job` starts the evaluator as a second `srun` after the training has ended well, so nothing the
evaluator does can fail the run: the job's exit status is the training's. It does not run when the
training failed, or when the run stopped early and requeued itself.

- The time limit must leave room for it. If the job runs out of time, the finished tasks are on disk;
  an evaluation job with the run's W&B path does the rest.
- A multi-GPU job keeps all its GPUs during the evaluation, which uses one.

## Writing to W&B

The numbers go into the finished run's summary through the public API. Reopening the run with
`wandb.init` would restart its clock and system metrics.

- **W&B's API shows a summary up to a minute late** (measured 2026-12-15 on 12 scratch runs; none lost a value): empty
  right after the run's end, and without the new values right after a write. A write sends the whole
  summary as it was read. So the evaluator writes only once the run's last heartbeat is 3 minutes old,
  and then reads the summary until the new values show, checking that no old one is gone.
- A run still going is never written to.
- When the write fails, the results are on disk; starting the evaluation again only logs them.

## How it was checked

| Check | Result |
|---|---|
| `ScoringLM` against lm-eval's own Hugging Face wrapper, on Pythia-70m: all 18 entries of `full`, 40 questions per task (BLiMP: per phenomenon), 7,560 requests | the same scores, and the same greedy answer to every request. Log-likelihoods differ by at most 0.023, the rounding of that model's fp32 logits (up to 1,086 in size): both wrappers are equally far from a float64 reference |
| AME h12 (`b4jgmwco`) on 1,000 LAMBADA passages: the evaluator (reference kernel, padded batches) against plain forwards of one passage at a time with flex | no answer differs; the largest change of a log-likelihood is 1.6e-5. Dense h12 the same, 2.6e-5 |
| A real Slurm job in small (entropy, A100; a 200-step h4 AME, otherwise as `configs/standard`) | trained, exported, then scored itself on `fast` in 7 minutes: six columns in the run's own W&B record beside `final_ce`, its history intact, job status the training's |
| W&B: 12 finished scratch runs of 400–900 metrics, written to 7–330 s after their end | every write kept, no metric lost, visible after at most 63 s |
| The whole CPU test suite, with the new code (4297a6ce, 2026-12-15) | 982 tests pass |
| `tests/test_downstream.py` | the arithmetic against unbatched forwards and against lm-eval's wrapper on a random model; the suites against lm-eval's task files; files, reuse, failures, W&B, finding a model; `exp.job` run under bash with stand-ins for Slurm; a tiny run trained, exported and scored |

## Adding a task

Add it to `HEADLINE` in `src/core/downstream.py` with the metric to log, and to a suite if every model
should have it. It has to be a task made of log-likelihoods (`output_type: multiple_choice` or
`loglikelihood`); generation is not supported.

`EVALUATOR_VERSION` goes up when a change can move a score: older results are then scored again.
