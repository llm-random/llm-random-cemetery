"""Downstream tasks: a trained model's scores on standard benchmarks, through lm-eval.

documents/notes/downstream_tasks.md. One evaluator, started in two ways:

- after training: exp.job's last step scores the run's final export on
  `downstream.tasks` (configs/standard: the `fast` suite), in a process of its own, so
  nothing it does can fail the run;
- on demand: an evaluation job (configs/downstream) scores the trained models named in
  `downstream.models`.

A model is read only through its export (src/core/export.py). Each task leaves

- `<export>/downstream/<task>_<n>shot.json`: the logged number, what it was measured
  on, and lm-eval's own results; a task whose file is there is not scored again;
- `<export>/downstream/<task>_<n>shot_samples.jsonl.gz`: one line per question;
- one number in the summary of the run's W&B record, under `<task>/<n>`.

By hand, from the repo's root:

    python -m src.core.downstream --tasks fast --model <export, checkpoint or W&B run>
"""

import argparse
import contextlib
import datetime
import glob
import gzip
import json
import logging
import os
import re
import sys
import time
import uuid

from src.core.utils import isolate_triton_cache

logger = logging.getLogger(__name__)

# The one number a task logs. Where lm-eval has several, the one that told trained
# models apart best (documents/notes/downstream_tasks.md, "Which number").
HEADLINE = {
    "hellaswag": "acc_norm",
    "arc_easy": "acc",
    "arc_challenge": "acc",
    "piqa": "acc_norm",
    "sciq": "acc",
    "openbookqa": "acc",
    "social_iqa": "acc",
    "winogrande": "acc",
    "lambada_openai": "acc",
    "blimp": "acc",
}
# `<task>/<n-shot>`: also the W&B column. FAST is what a training is scored on when it
# ends; its 5-shot tasks are the two where examples in the context moved AME and dense
# apart the most (notes, "The suites").
FAST = (
    "hellaswag/0",
    "arc_easy/0",
    "lambada_openai/0",
    "piqa/0",
    "sciq/0",
    "blimp/0",
    "arc_easy/5",
    "sciq/5",
)
FULL = FAST + (
    "arc_challenge/0",
    "openbookqa/0",
    "social_iqa/0",
    "winogrande/0",
    "hellaswag/5",
    "piqa/5",
    "arc_challenge/5",
    "openbookqa/5",
    "social_iqa/5",
    "winogrande/5",
)
SUITES = {"fast": FAST, "full": FULL}

# The dataset ships as a loading script, which `datasets` runs only when told to.
SCRIPT_DATASETS = ("social_iqa",)

FOLDER = "downstream"
RECORD_FORMAT = "nano-downstream"
# Raised by a change that can move a score: records of older versions are then scored
# again instead of being reused.
EVALUATOR_VERSION = 1
# fp32 weights and sums, TF32 products on a GPU: half the time of plain fp32, and the
# same answers but for 1 to 3 in 10,000 (notes, "Numerics").
NUMERICS = "tf32"

_NAME = re.compile(r"([A-Za-z0-9_]+)/(\d+)")


def split_name(name):
    """`hellaswag/5` -> ("hellaswag", 5)."""
    match = _NAME.fullmatch(str(name))
    if match is None:
        raise ValueError(
            f"a downstream task is <task>/<n-shot>, e.g. hellaswag/0; got {name!r}"
        )
    task, shots = match.group(1), int(match.group(2))
    if task not in HEADLINE:
        raise ValueError(
            f"downstream task {task!r} has no logged number: add it to HEADLINE in "
            f"src/core/downstream.py (known: {', '.join(sorted(HEADLINE))})"
        )
    return task, shots


def resolve_tasks(spec):
    """`downstream.tasks` as a checked list: a suite's name, or the names themselves.
    Null is no task."""
    if spec is None:
        return []
    if isinstance(spec, str):
        if spec not in SUITES:
            raise ValueError(
                f"downstream.tasks: {spec!r} is not a suite ({', '.join(SUITES)}); "
                "give single tasks as a list, e.g. [hellaswag/0]"
            )
        return list(SUITES[spec])
    names = [str(name) for name in spec]
    for name in names:
        split_name(name)
    if len(set(names)) != len(names):
        raise ValueError(f"downstream.tasks names a task twice: {names}")
    return names


# ---------------------------------------------------------------------------
# Scoring one model.


def record_path(export, name):
    task, shots = split_name(name)
    return os.path.join(export, FOLDER, f"{task}_{shots}shot.json")


def samples_path(export, name):
    return record_path(export, name)[: -len(".json")] + "_samples.jsonl.gz"


def read_record(export, name):
    """A task's finished record, or None when it has to be scored (again)."""
    import lm_eval

    try:
        with open(record_path(export, name), encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError):
        return None
    current = (RECORD_FORMAT, EVALUATOR_VERSION, lm_eval.__version__)
    found = (record.get("format"), record.get("version"), record.get("lm_eval_version"))
    return record if found == current else None


@contextlib.contextmanager
def _replacing(path):
    """A temporary name to write to; the finished file then takes `path`'s place. The
    name is new each time, since two jobs may score one model at once."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(temporary)


def _sample_lines(samples):
    """One compact JSON line per question. The prompt is left out: lm-eval rebuilds it
    from `doc_id`, and `doc_hash` shows that two files speak of the same question."""
    for task, questions in samples.items():
        for sample in questions:
            choices = [response[0] for response in sample["filtered_resps"]]
            line = {
                "task": task,
                "doc_id": sample["doc_id"],
                "doc_hash": sample["doc_hash"],
                "target": sample["target"],
                "logprobs": [round(float(value), 5) for value in choices],
            }
            for metric in sample["metrics"]:
                line[metric] = round(float(sample[metric]), 5)
            yield json.dumps(line)


@contextlib.contextmanager
def _tf32_products():
    """NUMERICS, while a task is scored."""
    from torch.backends.cuda import matmul

    before = matmul.allow_tf32
    matmul.allow_tf32 = True
    try:
        yield
    finally:
        matmul.allow_tf32 = before


@contextlib.contextmanager
def _data_from_disk_first():
    """lm-eval's data, read from disk where it is there already.

    `datasets` asks the hub about every dataset, also one it has on disk: 879 requests
    for BLiMP's 67 parts, which take two minutes, and of a few jobs that score at once
    the hub refuses some (429, 2026-12-16). Here only what is not on disk is asked for.
    """
    import datasets

    load = datasets.load_dataset

    def load_dataset(*args, **kwargs):
        offline = datasets.config.HF_HUB_OFFLINE
        verbosity = datasets.logging.get_verbosity()
        datasets.config.HF_HUB_OFFLINE = True
        # Reading from disk warns, each time, that the hub could not be reached.
        datasets.logging.set_verbosity_error()
        try:
            return load(*args, **kwargs)
        except Exception:  # noqa: BLE001 -- not on disk, or not whole
            pass
        finally:
            datasets.config.HF_HUB_OFFLINE = offline
            datasets.logging.set_verbosity(verbosity)
        return load(*args, **kwargs)

    datasets.load_dataset = load_dataset
    try:
        yield
    finally:
        datasets.load_dataset = load


def score(lm, name, task_manager, limit=None):
    """(the logged number, lm-eval's results) of one `<task>/<n-shot>`."""
    import datasets
    from lm_eval import simple_evaluate

    task, shots = split_name(name)
    if task in SCRIPT_DATASETS:
        datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
    # The bootstrap would fork a process per core out of this one, the GPU's.
    os.environ.setdefault("DISABLE_MULTIPROC", "1")
    with _tf32_products(), _data_from_disk_first():
        results = simple_evaluate(
            model=lm,
            tasks=[task],
            num_fewshot=shots,
            limit=limit,
            task_manager=task_manager,
            bootstrap_iters=1000,  # for LAMBADA's perplexity; the rest have formulas
        )
    # A task can fix its own n-shot, which lm-eval then keeps without a word.
    used = set(results["n-shot"].values())
    if used != {shots}:
        raise ValueError(f"lm-eval ran {task} at {sorted(used)} shots, not {shots}")
    return float(results["results"][task][f"{HEADLINE[task]},none"]), results


def _save(export, name, value, results, details):
    """Write a task's two files; the record last, since it marks the task as done."""
    from lm_eval.utils import handle_non_serializable

    samples = results.pop("samples")
    with _replacing(samples_path(export, name)) as path:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in _sample_lines(samples))
    task, shots = split_name(name)
    record = {
        "format": RECORD_FORMAT,
        "version": EVALUATOR_VERSION,
        "task": task,
        "num_fewshot": shots,
        "metric": HEADLINE[task],
        "value": value,
        **details,
        "lm_eval_version": results["lm_eval_version"],
        "lm_eval": results,
    }
    with _replacing(record_path(export, name)) as path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, default=handle_non_serializable)


def evaluate_export(export, tasks, device=None, overwrite=False, limit=None, log=True):
    """Score an export on `tasks`; return ({name: number}, {name: error}).

    Each finished task is on disk before the next one starts, so an evaluation that is
    cut short goes on from there when started again. The numbers reach W&B together, at
    the end, unless `log` is off. With `limit`, a quick look at the first questions,
    nothing is written or logged.
    """
    import torch

    from src.core.export import load_export, read_meta
    from src.core.utils import git_commit

    export = os.path.abspath(export)
    meta = read_meta(export)
    quick = limit is not None
    values, errors = {}, {}
    for name in tasks:
        record = None if overwrite or quick else read_record(export, name)
        if record is not None:
            values[name] = record["value"]
            logger.info(f"{name}: {record['value']:.4f}, scored before")

    waiting = [name for name in tasks if name not in values]
    if waiting:
        from lm_eval.tasks import TaskManager

        from src.core.lm_eval_model import export_lm

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        lm = export_lm(load_export(export, device=device, numerics="fp32"), device)
        task_manager = TaskManager()
        details = {
            "export": export,
            "model": {
                key: meta.get(key)
                for key in ("step", "final", "final_ce", "wandb", "code_commit")
            },
            "numerics": NUMERICS,
            "device": torch.cuda.get_device_name() if device == "cuda" else device,
            "evaluator_commit": git_commit(os.getcwd()),
        }
    # Two rounds: what fails is mostly a download, and by the second round the other
    # tasks have given it time.
    for name in waiting + waiting:
        if name in values:
            continue
        started, truncated = time.time(), lm.truncated
        try:
            value, results = score(lm, name, task_manager, limit)
            seconds = time.time() - started
            if not quick:
                now = datetime.datetime.now(datetime.timezone.utc).isoformat()
                details.update(
                    evaluated_at=now,
                    seconds=round(seconds, 1),
                    truncated_requests=lm.truncated - truncated,
                )
                _save(export, name, value, results, details)
        except Exception as error:  # noqa: BLE001 -- reported; the others still run
            logger.exception(f"{name} failed")
            errors[name] = f"{type(error).__name__}: {error}"
            continue
        errors.pop(name, None)
        values[name] = value
        logger.info(f"{name}: {value:.4f} ({seconds:.0f} s)")

    if log and not quick and values:
        log_to_wandb(meta.get("wandb"), values)
    return values, errors


# ---------------------------------------------------------------------------
# W&B.


# Seconds. W&B's API shows a run's summary up to a minute late: empty right after the
# run's end, and without a new value right after a write (notes, "Writing to W&B"). So
# nothing is written until a run has been over for this long, and a write has this long
# to show up.
SETTLED = 180


def _seconds_since_end(run):
    """0 while the run is still going. Its last heartbeat marks its end: what the API
    writes later does not move it."""
    if run.state == "running":
        return 0.0
    end = datetime.datetime.fromisoformat(run.heartbeat_at.replace("Z", "+00:00"))
    return time.time() - end.timestamp()


def log_to_wandb(ids, values, patience=600):
    """Set `values` in the summary of a finished W&B run, through the public API.

    Reopening the run with wandb.init would restart its clock and its system metrics.
    The API writes the whole summary as it was read. So a run that is still going, or
    has only just ended, is waited for, `patience` seconds at most; and the summary is
    read back, to see the new values in it and the old ones still there.
    """
    if not (ids and ids.get("entity") and ids.get("project") and ids.get("run_id")):
        logger.warning("The export names no W&B run; its scores stay in its folder")
        return
    import wandb

    path = f"{ids['entity']}/{ids['project']}/{ids['run_id']}"
    deadline = time.time() + patience
    while _seconds_since_end(run := wandb.Api().run(path)) < SETTLED:
        if time.time() > deadline:
            raise RuntimeError(f"W&B run {path} is still running; not logging to it")
        time.sleep(10)
    before = set(run.summary.keys())
    run.summary.update(values)
    deadline = time.time() + SETTLED
    while True:
        stored = wandb.Api().run(path).summary
        wrong = [key for key, value in values.items() if stored.get(key) != value]
        lost = before - set(stored.keys())
        if not wrong and not lost:
            break
        if time.time() > deadline:
            raise RuntimeError(
                f"W&B run {path} did not keep its summary: not set {wrong}, "
                f"lost {sorted(lost)[:10]}"
            )
        time.sleep(10)
    logger.info(f"W&B {path}: {', '.join(sorted(values))}")


# ---------------------------------------------------------------------------
# Finding a model.


def _exports_in(folder):
    """(folder, meta) of every export at any depth of `folder`, newest first."""
    from src.core.export import META_FILE, read_meta

    found = []
    for path in glob.glob(os.path.join(folder, "**", META_FILE), recursive=True):
        try:
            found.append((os.path.dirname(path), read_meta(os.path.dirname(path))))
        except (OSError, ValueError):
            continue
    return sorted(found, key=lambda item: os.path.getmtime(item[0]), reverse=True)


def _wandb_path(model):
    """`entity/project/run_id` out of that, or out of the run's URL; else None."""
    match = re.fullmatch(r"([^/:]+)/([^/]+)/([^/]+)", model) or re.match(
        r"https?://[^/]+/([^/]+)/([^/]+)/runs/([^/?#]+)", model
    )
    return "/".join(match.groups()) if match else None


def _run_checkpoint(config):
    """The final checkpoint of a run, from the W&B record of where its jobs ran."""
    job = config["run_env"]
    jobs = list(config.get("run_env_history") or []) or [job]
    trainer = config["trainer"]
    tried = []
    for job in reversed(jobs):
        folder = os.path.join(job["working_dir"], trainer["checkpoint"]["save"]["path"])
        if job.get("slurm_job_id") and job.get("slurm_array_task_id"):
            folder = os.path.join(
                folder, str(job["slurm_job_id"]), str(job["slurm_array_task_id"])
            )
        tried.append(os.path.join(folder, f"step_{trainer['n_steps'] - 1}"))
        if os.path.isdir(tried[-1]):
            return tried[-1]
    raise FileNotFoundError(
        "no final checkpoint here; the run trained elsewhere, or it is gone: "
        + ", ".join(tried)
    )


def find_export(model):
    """The export of one entry of `downstream.models`: an export's folder, a
    checkpoint's (`step_<s>`), or a W&B run (`entity/project/run_id`, or its URL).

    A model that has no export yet gets one first, beside its checkpoint
    (src.core.export.convert_checkpoint).
    """
    from src.core import export as ex

    if os.path.isdir(model):
        try:
            ex.read_meta(model)
            return os.path.abspath(model)
        except (OSError, ValueError):
            pass
        checkpoint = os.path.abspath(model)
        if not os.path.exists(os.path.join(checkpoint, ex.CONFIG_FILE)):
            raise ValueError(
                f"{model} is neither an export nor a checkpoint with its config; "
                "name the run by its W&B path instead"
            )
        config = ex.config_container(ex.read_config(checkpoint))
        with open(os.path.join(checkpoint, ex.META_FILE), encoding="utf-8") as f:
            manifest = json.load(f)
        ids, final_ce = manifest.get("wandb"), manifest.get("final_ce")
        source = f"file:{os.path.join(checkpoint, ex.CONFIG_FILE)}"
    else:
        path = _wandb_path(model)
        if path is None:
            raise ValueError(f"{model}: no such folder, and not a W&B run")
        config, final_ce, ids = ex.from_wandb(path)
        if not config.get("run_env"):
            raise ValueError(f"{path} does not say where it ran: name its folder")
        save = config["trainer"]["checkpoint"]["save"]
        if not save.get("path"):
            raise ValueError(f"{path} saved no checkpoint")
        # Where a run leaves its exports, and where default_export_dir puts the export
        # of one that saved under an absolute path.
        for place in (
            save.get("export_path") or "export",
            os.path.join(save["path"], "export"),
        ):
            for folder, meta in _exports_in(
                os.path.join(config["run_env"]["working_dir"], place)
            ):
                run_id = (meta.get("wandb") or {}).get("run_id")
                if meta.get("final") and run_id == ids["run_id"]:
                    return folder
        checkpoint = _run_checkpoint(config)
        source = f"wandb:{path}"

    default = ex.default_export_dir(checkpoint, config)
    if default is not None and os.path.isdir(default):
        return default
    logger.info(f"{checkpoint} has no export; converting it")
    return ex.convert_checkpoint(
        checkpoint, config, final_ce=final_ce, wandb=ids, config_from=source
    )


def trained_export(config):
    """The final export of the run this job has just trained."""
    from src.core.export import read_meta, run_export_dirs

    path = config["trainer"]["checkpoint"]["save"].get("export_path")
    folders = run_export_dirs(path) if path else []
    finals = [folder for folder in folders if read_meta(folder).get("final")]
    if not finals:
        raise FileNotFoundError(f"the run left no final export under {path!r}")
    return os.path.abspath(max(finals, key=os.path.getmtime))


# ---------------------------------------------------------------------------
# Starting it.


def check_job(point):
    """One grid point of an evaluation job (configs/downstream), checked by
    run_exp.py before anything is submitted. Returns its `downstream` node, typed."""
    from omegaconf import OmegaConf

    from src.definitions import DownstreamSchema

    point = dict(point)
    if point.get("model"):
        raise ValueError(
            "the config both trains a model and names downstream.models, trained ones "
            "to score: a training run is scored by itself, after training"
        )
    node = OmegaConf.merge(OmegaConf.structured(DownstreamSchema), point["downstream"])
    models = [node.models] if isinstance(node.models, str) else node.models
    for model in models or [None]:
        # The folders are the cluster's: only their form can be checked here.
        if not isinstance(model, str) or not (
            os.path.isabs(model) or _wandb_path(model)
        ):
            raise ValueError(
                "downstream.models takes W&B runs (entity/project/run_id or the URL) "
                f"and full paths of exports and checkpoints, got {model!r}"
            )
    if not resolve_tasks(node.tasks):
        raise ValueError("downstream.tasks is empty: nothing to evaluate")
    return node


def is_job(point):
    """Whether a config is an evaluation job: it names the models to score."""
    return bool((dict(point).get("downstream") or {}).get("models"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--config", help="a job's generated config: exp.job's call")
    what.add_argument(
        "--model", action="append", help="an export, a checkpoint or a W&B run"
    )
    parser.add_argument("--tasks", help="fast, full, or hellaswag/0,piqa/5,...")
    parser.add_argument("--overwrite", action="store_true", help="score again")
    parser.add_argument("--no-wandb", action="store_true", help="write files only")
    parser.add_argument(
        "--limit", type=int, help="a quick look at N questions; nothing is saved"
    )
    args = parser.parse_args(argv)

    # This file's progress, not the libraries': a job's log is read afterwards.
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    for name in (__name__, "src"):
        logging.getLogger(name).setLevel(logging.INFO)
    logging.getLogger("lm_eval").setLevel(logging.ERROR)
    os.environ.setdefault("TQDM_DISABLE", "1")
    isolate_triton_cache()  # a GDN-2 model compiles its kernel here too

    models, overwrite = args.model, args.overwrite
    spec = args.tasks
    if spec is not None and spec not in SUITES:
        spec = spec.split(",")
    if args.config:
        from src.core.export import config_container
        from omegaconf import OmegaConf

        config = config_container(OmegaConf.load(args.config))
        node = config.get("downstream") or {}
        spec = node.get("tasks") if spec is None else spec
        overwrite = overwrite or bool(node.get("overwrite"))
        models = node.get("models")
        models = [models] if isinstance(models, str) else models
    tasks = resolve_tasks(spec)
    if not tasks:
        logger.info("No downstream tasks asked for")
        return 0

    failed = False
    for model in models or [None]:
        try:
            export = trained_export(config) if model is None else find_export(model)
            logger.info(f"Downstream tasks for {export}: {', '.join(tasks)}")
            values, errors = evaluate_export(
                export,
                tasks,
                overwrite=overwrite,
                limit=args.limit,
                log=not args.no_wandb,
            )
        except Exception:  # noqa: BLE001 -- reported; the other models still run
            logger.exception(f"Downstream tasks failed for {model or 'this run'}")
            failed = True
            continue
        failed = failed or bool(errors)
        print(f"\n{export}")
        for name in tasks:
            result = f"{values[name]:.4f}" if name in values else errors[name]
            print(f"  {name:20s} {result}")
        sys.stdout.flush()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
