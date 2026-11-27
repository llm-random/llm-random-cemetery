import os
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
):
    run_id = None
    if isinstance(metric_logger, WandbLogger):
        run_id = metric_logger.run.id

    path = step_checkpoint_path(save_config.path, step)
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
# from, how it continues, and the infrastructure it runs on (cluster paths, the
# metric logger, Slurm settings).
FINGERPRINT_EXCLUDE = (
    "trainer.checkpoint.load",
    "trainer.checkpoint.resume",
    "trainer.checkpoint.resume_allow",
    "infrastructure",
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
