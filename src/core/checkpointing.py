import os
import re
from typing import Optional
import warnings

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
import torch.distributed.checkpoint as dcp

from src.core.metric_loggers import WandbLogger
import logging

from src.core.memory_parallel import get_controller

logger = logging.getLogger(__name__)


def _unrequested_model_keys(checkpoint_path, model) -> list:
    """Model tensors a DCP checkpoint holds that `model` does not ask for."""
    prefix = "app.model."
    metadata = dcp.FileSystemReader(checkpoint_path).read_metadata()
    saved = {
        key[len(prefix) :]
        for key in metadata.state_dict_metadata
        if key.startswith(prefix)
    }
    return sorted(saved - set(get_model_state_dict(model)))


def _strict_except_banks(model, incompatible):
    """Strict loading, minus the memory-parallel banks.

    The banks are registered parameters that the state dict deliberately leaves out
    (they travel in sidecars). torch's set_state_dict checks every parameter by name
    when the names carry a wrapper prefix -- DDP's `module.` -- so a strict load into a
    DDP-wrapped model reports each bank missing. The load runs non-strict and this
    applies the strictness itself: nothing unexpected, nothing missing but banks.
    """
    banks = get_controller(model)
    bank_keys = {bank.fqn for bank in banks.banks} if banks is not None else set()
    missing = [key for key in incompatible.missing_keys if key not in bank_keys]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"checkpoint does not match the model: missing {missing[:8]}, "
            f"unexpected {list(incompatible.unexpected_keys)[:8]}"
        )


class TrainingState(Stateful):
    def __init__(self, model, optimizer, scheduler):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

    def state_dict(self):
        # this line automatically manages FSDP FQN's, as well as sets the default state dict type to FSDP.SHARDED_STATE_DICT
        model_state_dict, optimizer_state_dict = get_state_dict(
            self.model, self.optimizer
        )
        return {
            "model": model_state_dict,
            "optim": optimizer_state_dict,
            "scheduler": self.scheduler.state_dict(),
        }

    def load_state_dict(self, state_dict):
        incompatible = set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optim"],
            options=StateDictOptions(strict=False),
        )
        _strict_except_banks(self.model, incompatible)
        self.scheduler.load_state_dict(state_dict["scheduler"])


class ModelState(Stateful):
    """TrainingState's model half, for a weights-only load. Under the same keys
    (the "model" entry of the "app" state), so DCP reads only the model's tensors
    from a checkpoint TrainingState wrote, never the optimizer's or the
    scheduler's."""

    def __init__(self, model):
        self.model = model

    def state_dict(self):
        return {"model": get_model_state_dict(self.model)}

    def load_state_dict(self, state_dict):
        incompatible = set_model_state_dict(
            self.model,
            model_state_dict=state_dict["model"],
            options=StateDictOptions(strict=False),
        )
        _strict_except_banks(self.model, incompatible)


def step_checkpoint_path(path, step):
    """The folder a checkpoint for `step` is written to.

    `Trainer.step` starts at `start_step - 1`, so it is -1 before the first step runs.
    A run with `n_steps: 0` -- which is how a finalize or conversion pass is configured
    -- never advances it, and `_should_save_final_checkpoint` is satisfied at
    `step >= n_steps - 1`, so the checkpoint was written to a folder literally named
    `step_-1`. Nothing downstream parses that, but it is a negative index leaking into
    a path, and it is what an operator has to go looking for after a finalize run.
    Such a pass has completed no steps, so it is step 0.
    """
    full_config_path = get_full_checkpoint_path(path)
    return f"{full_config_path}/step_{max(step, 0)}"


def save_training_state(
    save_config,
    step,
    processed_tokens,
    metric_logger=None,
    folder=None,
):
    run_id = None
    if isinstance(metric_logger, WandbLogger) and metric_logger.run is not None:
        run_id = metric_logger.run.id

    path = folder or step_checkpoint_path(save_config.path, step)
    torch.save(
        {"next_step": step + 1, "run_id": run_id, "processed_tokens": processed_tokens},
        f"{path}/{save_config.training_state_filename}",
    )

    logger.info(
        f"Saved training state in '{path}/{save_config.training_state_filename}'"
    )


def get_full_checkpoint_path(path):
    slurm_array_task_id = os.getenv("SLURM_ARRAY_TASK_ID")
    slurm_job_id = os.getenv("SLURM_JOB_ID")

    if slurm_array_task_id and slurm_job_id:
        return f"{path}/{slurm_job_id}/{slurm_array_task_id}"
    else:
        return f"{path}"


def load_training_state(load_config):
    training_start_config = {"next_step": 0, "run_id": None, "processed_tokens": 0}

    if load_config.training_state_filename == None:
        logger.info("No training_state_filename. Starting training from step 0.")
        return training_start_config

    load_path = load_config.path
    if load_path is None:
        logger.warning(
            "Checkpoint load_path is not set. Starting training from scratch."
        )
        return training_start_config
    os.makedirs(load_path, exist_ok=True)

    training_state_path = f"{load_path}/{load_config.training_state_filename}"
    if os.path.isfile(training_state_path):
        return torch.load(training_state_path)
    else:
        logger.warning(
            f"Training state file '{training_state_path}' not found. "
            "Starting training from scratch."
        )

    return training_start_config


def load_checkpoint_from_file(load_config, model, optimizer, scheduler):
    checkpoint_path = load_config.path
    if checkpoint_path is None:
        return
    # A weights-only load (checkpoint.load.only_weights) reads the weights and
    # nothing else; the optimizer and the scheduler stay as built. Loading their
    # states first, to be discarded, failed on a checkpoint whose param groups
    # differ -- a pre-merge AME checkpoint (bank_lr_ratio 1, no bank group) into
    # a run at 4 -- and the banks' sidecar handed back their Adam moments
    # (documents/notes/archive/review_issues.md, N3).
    only_weights = bool(getattr(load_config, "only_weights", False))

    if checkpoint_path is not None:
        # Dispatch on what is on disk, not on how the model is wrapped (T3): a DCP
        # checkpoint loads into any model -- DCP reshards it to this run's layout --
        # and the torch.save file older checkpoints hold loads into a plain one.
        if os.path.exists(os.path.join(checkpoint_path, ".metadata")):
            # DCP reads only the keys the model asks for, so a checkpoint holding
            # tensors this model lacks would load "fine" and drop them. Missing
            # keys DCP refuses itself.
            extra = _unrequested_model_keys(checkpoint_path, model)
            if extra:
                raise ValueError(
                    f"{checkpoint_path} holds model tensors this model does not "
                    f"have: {extra[:8]}"
                )
            if only_weights:
                state_dict = {"app": ModelState(model)}
            else:
                state_dict = {"app": TrainingState(model, optimizer, scheduler)}
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="torch.distributed is disabled"
                )
                dcp.load(state_dict=state_dict, checkpoint_id=checkpoint_path)
            logger.debug(f"Loaded DCP checkpoint from '{checkpoint_path}'")
        elif (
            isinstance(model, FSDP)
            or model.__module__ == "torch.distributed.fsdp._fully_shard._fully_shard"
        ):
            raise ValueError(
                f"{checkpoint_path} holds a single-file (torch.save) checkpoint, "
                "which loads only into an unsharded model: load it on one GPU, or "
                "export it with scripts/convert_checkpoint.py"
            )
        else:
            # Non-sharded load
            checkpoint_model = (
                f"{checkpoint_path}/{load_config.model_checkpoint_filename}"
            )
            checkpoint = torch.load(checkpoint_model)
            logger.info(f"Loading model from '{checkpoint_path}'")
            model.load_state_dict(checkpoint["model"])
            if not only_weights:
                optimizer.load_state_dict(checkpoint["optim"])
                scheduler.load_state_dict(checkpoint["scheduler"])
                logger.info(f"Loaded non-sharded sheduler from '{checkpoint_path}'")
            logger.debug(f"Loaded non-sharded checkpoint from '{checkpoint_path}'")

        # The memory-parallel banks are not in either state_dict above: they are
        # plain (non-DTensor) column slices that share one fully-qualified name
        # across ranks, so they travel as a rank-local sidecar.
        banks = get_controller(model)
        if banks is not None:
            banks.load(checkpoint_path, with_optimizer=not only_weights)


# ---------------------------------------------------------------------------
# The checkpoint manifest (documents/notes/ame_inference_plan.md, T1 and format 2):
# config.yaml and meta.json beside every checkpoint, meta.json written last, after
# every rank's files exist, so it can list them.

CHECKPOINT_FORMAT = "nano-checkpoint"
CHECKPOINT_FORMAT_VERSION = 2
CONFIG_FILE = "config.yaml"
META_FILE = "meta.json"

# What a continuation may change without being a different run: where it loads
# from, how it continues, the infrastructure it runs on (cluster paths, the metric
# logger, Slurm settings), and what the trained model is scored on afterwards.
FINGERPRINT_EXCLUDE = (
    "trainer.checkpoint.load",
    "trainer.checkpoint.resume",
    "trainer.checkpoint.resume_allow",
    "infrastructure",
    "downstream",
)


def _without(config, dotted_keys):
    import copy

    pruned = copy.deepcopy(config)
    for dotted in dotted_keys:
        node, parts = pruned, dotted.split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return pruned


def config_fingerprint(config) -> Optional[str]:
    """A hash of the resolved config, without the keys a continuation may change."""
    import hashlib
    import json

    if config is None:
        return None
    blob = json.dumps(
        _without(config, FINGERPRINT_EXCLUDE), sort_keys=True, default=str
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def config_differences(a, b, exclude=FINGERPRINT_EXCLUDE) -> list:
    """Dotted keys whose values differ between two configs (excluded keys left out)."""

    def flatten(node, prefix=""):
        if isinstance(node, dict):
            out = {}
            for key, value in node.items():
                out.update(flatten(value, f"{prefix}{key}."))
            return out
        return {prefix[:-1]: node}

    flat_a = flatten(_without(a, exclude))
    flat_b = flatten(_without(b, exclude))
    return sorted(
        key
        for key in set(flat_a) | set(flat_b)
        if flat_a.get(key, "<missing>") != flat_b.get(key, "<missing>")
    )


def write_checkpoint_meta(folder, config, meta) -> dict:
    """config.yaml, then meta.json listing every file in `folder` with its size.

    Called on rank 0 once every rank has written its part; meta.json is the last file
    written, so a folder whose meta.json is missing is incomplete by construction.
    """
    import datetime
    import json

    from omegaconf import OmegaConf

    if config is not None:
        with open(os.path.join(folder, CONFIG_FILE), "w", encoding="utf-8") as f:
            f.write(OmegaConf.to_yaml(OmegaConf.create(config)))
    files = {
        name: os.path.getsize(os.path.join(folder, name))
        for name in sorted(os.listdir(folder))
        if name != META_FILE and os.path.isfile(os.path.join(folder, name))
    }
    record = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_FORMAT_VERSION,
        **meta,
        "config_fingerprint": config_fingerprint(config),
        "files": files,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    temporary = os.path.join(folder, META_FILE + ".tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    os.replace(temporary, os.path.join(folder, META_FILE))
    return record


def read_checkpoint_meta(folder) -> Optional[dict]:
    """The manifest of a checkpoint folder, or None when it has none."""
    import json

    path = os.path.join(folder, META_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Format 2, the resume checkpoint (documents/notes/ame_inference_plan.md, R1/R2):
# what a continuation needs beyond the model and optimizers, how a checkpoint is
# written so a half-written one is never used, and which checkpoints are kept.

RESUME_STATE = "resume_state_rank{rank}.pt"
TRAINER_STATE = "trainer_state.pt"
TMP_SUFFIX = ".tmp"
_STEP_DIR = re.compile(r"step_(\d+)")


def rng_state() -> dict:
    """This process's random state: torch (CPU and every CUDA device), python, numpy."""
    import random

    import numpy as np

    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def set_rng_state(state: dict) -> None:
    import random

    import numpy as np

    torch.set_rng_state(state["torch"])
    cuda = state.get("cuda")
    if cuda is not None and torch.cuda.is_available():
        if len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda)
        else:
            logger.warning(
                f"CUDA random state saved for {len(cuda)} devices, "
                f"{torch.cuda.device_count()} visible now; not restored"
            )
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def run_checkpoint_dirs(save_path) -> list:
    """Every `step_*` folder (finished or `.tmp`) this run's checkpoints live in.

    For a Slurm array task that is `<save.path>/*/<task>/`, across job ids: a job
    resubmitted to continue the run gets a new id but keeps its task. Outside an
    array get_full_checkpoint_path adds nothing, so it is `<save.path>/` itself.
    """
    import glob

    task = os.getenv("SLURM_ARRAY_TASK_ID")
    if task and os.getenv("SLURM_JOB_ID"):
        pattern = os.path.join(save_path, "*", task, "step_*")
    else:
        pattern = os.path.join(save_path, "step_*")
    return sorted(glob.glob(pattern))


def is_complete(folder, meta=None) -> bool:
    """A checkpoint folder whose manifest exists and whose files all do, at the
    sizes the manifest records."""
    meta = meta if meta is not None else read_checkpoint_meta(folder)
    if meta is None or meta.get("format") != CHECKPOINT_FORMAT:
        return False
    for name, size in (meta.get("files") or {}).items():
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or os.path.getsize(path) != size:
            return False
    return True


def complete_checkpoints(save_path) -> list:
    """(step, folder, manifest) of every complete checkpoint of this run, oldest
    first. `.tmp` folders and incomplete ones are never returned."""
    found = []
    for folder in run_checkpoint_dirs(save_path):
        match = _STEP_DIR.fullmatch(os.path.basename(folder))
        if match is None or not os.path.isdir(folder):
            continue
        meta = read_checkpoint_meta(folder)
        if is_complete(folder, meta):
            found.append((int(match.group(1)), folder, meta))
    found.sort(key=lambda item: (item[0], os.path.getmtime(item[1])))
    return found


def same_run(meta, run_id, fingerprint) -> bool:
    """Whether a manifest belongs to this run: the same W&B run id when there is
    one, else the same config fingerprint."""
    saved = (meta.get("wandb") or {}).get("run_id")
    if run_id is not None or saved is not None:
        return saved == run_id
    return meta.get("config_fingerprint") == fingerprint


def remove_stale_temporaries(save_path, keep=()) -> list:
    """Delete `.tmp` folders a failed save left in this run's checkpoint folders."""
    import shutil

    removed = []
    for folder in run_checkpoint_dirs(save_path):
        if folder.endswith(TMP_SUFFIX) and folder not in keep:
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder)
            logger.info(f"Removed the unfinished checkpoint {folder}")
    return removed


def rotate_checkpoints(save_path, keep_last, run_id, fingerprint) -> list:
    """Keep this run's newest `keep_last` periodic checkpoints, delete the older ones.
    Final checkpoints and other runs' folders are never touched."""
    import shutil

    periodic = [
        folder
        for _, folder, meta in complete_checkpoints(save_path)
        if not meta.get("final") and same_run(meta, run_id, fingerprint)
    ]
    doomed = periodic[: max(0, len(periodic) - keep_last)]
    for folder in doomed:
        shutil.rmtree(folder, ignore_errors=True)
        logger.info(f"Removed the periodic checkpoint {folder} (keep_last={keep_last})")
    return doomed


# ---------------------------------------------------------------------------
# Finding and checking a checkpoint to continue from (R2).

# resume_allow entries that are not config keys.
RESUME_ALLOW_WORDS = ("layout", "code")
# The config keys that describe a GPU layout: `layout` admits them too, since
# another layout cannot be reached without changing them. The global batch
# (common.batch_size) is not among them -- it is part of what the run trains.
LAYOUT_CONFIG_KEYS = (
    "trainer.distributed",
    "trainer.mem_parallel_size",
    "trainer.gradient_accumulation_steps",
)


def current_layout(config) -> dict:
    """The layout this process runs at, as the manifest records one: what takes
    effect, so no wrapping without CUDA (setup_distributed_training skips it)."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", world) or 1)
    from src.core.distributed_training import cpu_gloo

    trainer = config.get("trainer") or {}
    distributed = None
    # The condition setup_distributed_training wraps under -- CUDA, or the
    # NANO_CPU_GLOO test opt-in with a process group -- so the layout compared is
    # the one that takes effect.
    if torch.cuda.is_available() or (cpu_gloo() and torch.distributed.is_initialized()):
        requested = trainer.get("distributed") or {}
        for kind in ("ddp", "fsdp2", "fsdp"):
            if requested.get(kind):
                distributed = kind
                break
    return {
        "world_size": world,
        "nnodes": max(1, world // max(1, local)),
        "distributed": distributed,
        "mem_parallel_size": trainer.get("mem_parallel_size") or None,
    }


def find_resume_checkpoint(save_path, resume) -> Optional[str]:
    """The folder to continue from: for `auto` the newest complete checkpoint of
    this run (None when there is none yet), else the folder `resume` names, which
    must be complete."""
    if not resume:
        return None
    if resume == "auto":
        found = complete_checkpoints(save_path)
        return found[-1][1] if found else None
    folder = os.path.abspath(resume)
    if not is_complete(folder):
        raise ValueError(
            f"trainer.checkpoint.resume={resume!r} is not a complete checkpoint "
            "(no manifest, or a file it lists is missing)"
        )
    return folder


def resume_problems(folder, config, code_commit, allow=()) -> list:
    """Why this process may not continue from `folder`, as readable lines; empty
    when it may. `allow` (trainer.checkpoint.resume_allow) names what may differ:
    `layout`, `code`, or config keys (a key admits everything under it)."""
    from omegaconf import OmegaConf

    meta = read_checkpoint_meta(folder) or {}
    allow = list(allow or ())
    problems = []
    layout = current_layout(config)
    if meta.get("layout") != layout and "layout" not in allow:
        problems.append(
            f"layout: written at {meta.get('layout')}, this run is {layout}. Exact "
            "continuation needs the same GPU layout; resume_allow: [layout] continues "
            "anyway (DCP and the v2 sidecars reshard), not bitwise"
        )
    if meta.get("code_commit") != code_commit and "code" not in allow:
        problems.append(
            f"code: written at commit {meta.get('code_commit')}, this run is at "
            f"{code_commit} (resume_allow: [code] to continue anyway)"
        )
    saved_path = os.path.join(folder, CONFIG_FILE)
    if os.path.exists(saved_path):
        saved = OmegaConf.to_container(OmegaConf.load(saved_path), resolve=True)
        admitted = [entry for entry in allow if entry not in RESUME_ALLOW_WORDS]
        if "layout" in allow:
            admitted += list(LAYOUT_CONFIG_KEYS)
        keys = [
            key
            for key in config_differences(saved, config)
            if not any(
                key == entry or key.startswith(entry + ".") for entry in admitted
            )
        ]
        if keys:
            problems.append(
                f"config differs at {keys[:12]}"
                + (f" (+{len(keys) - 12} more)" if len(keys) > 12 else "")
                + "; resume_allow: [<key>, ...] admits deliberate changes"
            )
    return problems


# ---------------------------------------------------------------------------
# Stopping cleanly and continuing (R5).

STOP_FILE = "STOP"  # in the run's working directory: stops every task running there
STOP_JOB_FILE = "STOP_{job}"  # stops one job; exp.job's USR1 trap writes it
REQUEUE_FILE = "REQUEUE_{job}"  # tells exp.job to requeue its job after a clean stop
_DEAD_JOB_STATES = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "NODE_FAIL",
    "PREEMPTED",
    "OUT_OF_MEMORY",
    "BOOT_FAIL",
    "DEADLINE",
}


def job_end_time() -> Optional[float]:
    """When this Slurm job's time limit ends, in epoch seconds; None outside Slurm.

    SLURM_JOB_END_TIME where Slurm sets it, else `squeue -o %e` (local time)."""
    import subprocess
    import time

    value = os.environ.get("SLURM_JOB_END_TIME")
    if value:
        try:
            return float(value)
        except ValueError:
            pass
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%e"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        return time.mktime(time.strptime(out, "%Y-%m-%dT%H:%M:%S"))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def job_alive(job_id) -> Optional[bool]:
    """Whether Slurm still has job `job_id` pending or running; None if unknown."""
    import subprocess

    try:
        result = subprocess.run(
            ["squeue", "-h", "-j", str(job_id), "-o", "%T"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    states = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    if result.returncode != 0 and not states:
        # squeue errors for a job it no longer knows: finished long ago.
        return False
    return bool(states - _DEAD_JOB_STATES)


def running_marker_path(save_path) -> str:
    task = os.getenv("SLURM_ARRAY_TASK_ID")
    name = (
        f"RUNNING_task{task}.json"
        if task and os.getenv("SLURM_JOB_ID")
        else "RUNNING.json"
    )
    return os.path.join(save_path, name)


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


def claim_run(save_path) -> str:
    """Mark this job as the one working on the run, or refuse if another is.

    The marker sits beside the run's checkpoints (one per array task). A marker
    left by a job that is gone -- killed, or this same job before a requeue -- is
    stale and is taken over."""
    import datetime
    import json
    import socket

    path = running_marker_path(save_path)
    me = {
        "job_id": os.getenv("SLURM_JOB_ID"),
        "task": os.getenv("SLURM_ARRAY_TASK_ID"),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            other = json.load(f)
        if other.get("job_id") and other["job_id"] != me["job_id"]:
            if job_alive(other["job_id"]):
                raise RuntimeError(
                    f"job {other['job_id']} is already working on this run ({path}); "
                    "two jobs would write the same checkpoints and W&B run"
                )
        elif (
            not other.get("job_id")
            and other.get("host") == me["host"]
            and other.get("pid") != me["pid"]
            and _pid_alive(other.get("pid"))
        ):
            raise RuntimeError(
                f"process {other['pid']} on this host is already working on this "
                f"run ({path})"
            )
        logger.info(f"Taking over the run from a job that is gone ({other})")
    os.makedirs(save_path, exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(me, f, indent=2)
    os.replace(path + ".tmp", path)
    return path


def release_run(path) -> None:
    """Remove this process's running marker (and only its own)."""
    import json

    if not path or not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            owner = json.load(f)
    except (OSError, ValueError):
        return
    if owner.get("pid") == os.getpid():
        os.remove(path)
