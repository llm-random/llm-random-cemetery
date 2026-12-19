# Downstream tasks

A trained model's scores on standard benchmarks, through EleutherAI's lm-eval. Code:
`src/core/downstream.py` (tasks, files, W&B, the command) and `src/core/lm_eval_model.py` (the model
as lm-eval sees it). Asked for by Maciej on 2026-12-15.

Status (2026-12-16): merged into `ame_main`. The baselines are scored:
[first results](#first-results-ame-falls-behind-where-the-context-matters).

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

- This puts your W&B key into the clone's `exp.job`, which other LEM users can read.
  [evaluation.md](../concepts/evaluation.md#submitting-without-leaving-your-wb-key-on-the-cluster)
  submits the same job without it.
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
| `arc_easy` | a school science answer, of 4 | 2,376 | 25% | `acc` | 0, 5 | 0, 5 |
| `lambada_openai` | the last word of a passage | 5,153 | ~0% | `acc` | 0 | 0 |
| `piqa` | how to do an everyday thing, of 2 | 1,838 | 50% | `acc_norm` | 0 | 0, 5 |
| `sciq` | a science answer, with the text that holds it, of 4 | 1,000 | 25% | `acc` | 0, 5 | 0, 5 |
| `blimp` | the grammatical sentence of a pair, over 67 phenomena | 67,000 | 50% | `acc` | 0 | 0 |
| `arc_challenge` | a harder school science answer, of 4 | 1,172 | 25% | `acc` | | 0, 5 |
| `openbookqa` | an elementary science answer, of 4 | 500 | 25% | `acc` | | 0, 5 |
| `social_iqa` | why somebody did something, of 3 | 1,954 | 33% | `acc` | | 0, 5 |
| `winogrande` | who or what a pronoun means, of 2 | 1,267 | 50% | `acc` | | 0, 5 |

(0 and 5 are n-shot: how many solved examples come before the question.)

- **`fast` is what every training is scored on** (chosen by Maciej, 2026-12-16): the five tasks that
  tell models of our size apart best; BLiMP, the only one about grammar; and ARC-easy and SciQ again at
  5-shot, where the model also has to use the examples in its context.
- **Why only two at 5-shot:** on ARC-easy and SciQ five examples moved AME and dense apart by 3 to 3.5
  points. On the other six it was 1.7 at the most (WinoGrande, which stays near chance), and HellaSwag
  and PIQA score nearly the same with and without examples. The two were picked after seeing AME's
  scores, so another method could show its gap on a task that only `full` has at 5-shot.
- `full` adds the other 5-shot versions and the rest of the usual set for small models, where ours score
  at most 8 points above chance.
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

## First results: AME falls behind where the context matters

The standard baselines (AME v4, dense v3), one run per model and column; dense h20 on 4 GPUs was run
twice. Scored on LEM, 2026-12-16; the numbers are also in each run's W&B record.

| AME / dense, % | h12 | h16 | h16, 4 GPUs | h20 | h20, 4 GPUs | AME − dense, mean |
|---|---|---|---|---|---|---|
| loss | 3.145 / 3.066 | 2.886 / 2.847 | 2.885 / 2.843 | 2.691 / 2.655 | 2.693 / 2.641, 2.653 | +0.048 |
| `lambada_openai/0` | 12.0 / 22.6 | 16.8 / 29.1 | 17.2 / 29.4 | 23.5 / 36.3 | 23.4 / 38.0, 36.3 | **−12.3** |
| `blimp/0` | 76.4 / 78.4 | 79.8 / 81.5 | 80.7 / 81.3 | 81.8 / 82.1 | 81.1 / 82.4, 82.1 | −1.2 |
| `hellaswag/0` | 31.5 / 31.4 | 37.6 / 36.7 | 37.5 / 36.5 | 44.4 / 43.9 | 44.4 / 44.9, 43.9 | +0.5 |
| `arc_easy/0` | 53.5 / 54.0 | 61.5 / 59.0 | 60.7 / 59.1 | 64.9 / 64.2 | 65.4 / 64.8, 63.5 | +1.1 |
| `piqa/0` | 63.5 / 62.2 | 66.5 / 66.0 | 66.1 / 65.0 | 68.7 / 69.1 | 69.4 / 68.8, 67.9 | +0.7 |
| `sciq/0` | 75.7 / 76.0 | 78.9 / 79.1 | 80.2 / 78.6 | 83.3 / 85.0 | 82.7 / 87.0, 84.7 | −0.8 |
| `arc_challenge/0` | 20.7 / 22.3 | 24.2 / 24.7 | 25.0 / 25.7 | 28.5 / 28.9 | 29.9 / 27.8, 28.8 | −0.3 |
| `openbookqa/0` | 20.6 / 19.6 | 22.2 / 21.6 | 21.6 / 21.6 | 23.8 / 24.8 | 26.0 / 24.0, 25.6 | +0.4 |
| `social_iqa/0` | 34.7 / 36.7 | 38.6 / 37.9 | 37.2 / 36.9 | 39.8 / 39.8 | 39.7 / 40.7, 40.4 | −0.4 |
| `winogrande/0` | 50.9 / 50.9 | 50.9 / 50.6 | 51.6 / 51.0 | 53.3 / 53.6 | 53.0 / 51.3, 52.2 | +0.4 |
| `hellaswag/5` | 31.2 / 31.7 | 36.6 / 36.5 | 36.8 / 36.4 | 44.2 / 43.9 | 43.3 / 44.4, 44.0 | −0.1 |
| `arc_easy/5` | 49.7 / 53.2 | 57.4 / 59.3 | 57.9 / 59.1 | 63.4 / 65.8 | 63.5 / 66.5, 65.6 | **−2.3** |
| `piqa/5` | 62.7 / 62.2 | 65.9 / 66.0 | 65.8 / 66.2 | 69.0 / 69.6 | 68.6 / 68.9, 68.2 | −0.1 |
| `sciq/5` | 72.5 / 76.5 | 81.4 / 81.3 | 79.7 / 83.9 | 83.3 / 89.0 | 84.6 / 89.7, 89.9 | **−3.8** |
| `arc_challenge/5` | 21.4 / 21.3 | 25.3 / 26.3 | 25.0 / 25.7 | 31.0 / 31.5 | 29.7 / 32.4, 30.3 | −0.7 |
| `openbookqa/5` | 18.2 / 18.8 | 21.6 / 20.2 | 22.8 / 21.0 | 25.2 / 26.0 | 25.6 / 24.4, 24.2 | +0.6 |
| `social_iqa/5` | 35.1 / 37.0 | 38.2 / 39.2 | 38.3 / 38.4 | 39.3 / 40.9 | 39.5 / 40.3, 41.2 | −1.2 |
| `winogrande/5` | 52.2 / 52.6 | 51.2 / 53.0 | 50.8 / 53.0 | 53.5 / 54.5 | 51.2 / 53.3, 52.2 | −1.3 |

- **Level with dense on every question task without examples,** −0.8 to +1.1 points on average, although
  AME's loss is 0.04–0.08 nats higher.
- **Far behind on LAMBADA, in every pair.** The loss gap explains 1 to 3 of the 11–14 points: the seven
  dense runs (these six and `pc13v40d`, h12 at 2⁻⁷) gain 3.35 points per −0.1 nat and scatter around that
  line by 0.8, and AME lies 8 to 12 points below it. AME h20 scores what dense h12 does, although its
  loss is 0.37 nats lower.
- **Examples in the context help AME less, in every pair.** Over the eight tasks with a 5-shot version,
  five examples change dense by +0.9 points on average and AME by −0.4. The difference is largest on
  ARC-easy (3.5 points, every pair) and SciQ (3.0, every pair but h16 on one GPU).
- Where LAMBADA is lost: the questions split by where the answer, the passage's last word, was seen before
  (h20, 1 GPU; the other pairs have the same pattern):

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
- **Not scored yet:** AME v5, the standard since 2026-12-07 (v4 and the read gate). Its two runs,
  `f61hxi18` (h12) and `apwaw6a9` (h16), are on entropy's H100 node, where job 53904 waits for a GPU.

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

Weights and sums are fp32, matrix products on the GPU are TF32. Measured on the h12 baselines (the
six 0-shot tasks of `fast`, 87,409 questions each, one A100):

| | Time without BLiMP, AME / dense | Answers that differ from fp32's, AME / dense | Mean change of a log-likelihood |
|---|---|---|---|
| fp32 | 165 s / 138 s | – | – |
| **fp32 with TF32 products** | 89 s / 84 s | 8 / 24 | 0.002 |
| bf16, as the runs trained | 82 s / 78 s | 230 / 289 | 0.04 |

### Cost

- `fast` takes 3.5 minutes at h12 on an H100 and about 4.5 at h20 (added up from the tasks' own times):
  under 2% of the training time of any standard run. BLiMP takes 95 seconds of them, at every size about
  the same: not the GPU but lm-eval's own work on 67,000 sentence pairs.
- `full` adds about 4 minutes at h12 and 6 at h20, two thirds of them 5-shot HellaSwag.
- The first evaluation on a cluster also downloads the data. After that it is read from disk and the
  Hugging Face hub is not asked, so many jobs can score at once. (lm-eval alone asks the hub each time:
  879 requests and two minutes for BLiMP. With 16 jobs at once on LEM, 2026-12-16, the hub refused one.)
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
| A real Slurm job in small (entropy, A100; a 200-step h4 AME, otherwise as `configs/standard`) | trained, exported, then scored itself on `fast` (then its six 0-shot tasks): six columns in the run's own W&B record beside `final_ce`, its history intact, job status the training's |
| The baselines on LEM (GPU jobs, 2026-12-16) | `full` scored and logged: 18 new columns in each run, `final_ce` and the rest of the record untouched |
| All 18 entries of `full` with the Hugging Face hub made unreachable, and four tasks with no data on disk | the first reads everything from disk, the second downloads what is missing |
| W&B: 12 finished scratch runs of 400–900 metrics, written to 7–330 s after their end | every write kept, no metric lost, visible after at most 63 s |
| The whole CPU test suite, with the new code (4297a6ce, 2026-12-15) | 982 tests pass |
| `tests/test_downstream.py` | the arithmetic against unbatched forwards and against lm-eval's wrapper on a random model; the suites against lm-eval's task files; files, reuse, failures, W&B, finding a model; `exp.job` run under bash with stand-ins for Slurm; a tiny run trained, exported and scored |

## Adding a task

Add it to `HEADLINE` in `src/core/downstream.py` with the metric to log, and to a suite if every model
should have it. It has to be a task made of log-likelihoods (`output_type: multiple_choice` or
`loglikelihood`); generation is not supported.

`EVALUATOR_VERSION` goes up when a change can move a score: older results are then scored again.
