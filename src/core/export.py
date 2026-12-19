"""The export: the one format analysis and eval code read a trained model from.

documents/notes/ame_inference_plan.md, "Format 1: the export". One folder per export:

    model.safetensors   the plain model's state_dict, full tensors, fp32
    config.yaml         the run's resolved config
    meta.json           provenance, and how the model was trained
    token_counts.pt     only when count_token_updates was on

The *plain model* is `instantiate(config.model)` with nothing applied: no
memory-parallel controller, no FSDP2 or DDP, no compile. AME's Q/K banks are then
ordinary `nn.Embedding`s (`q_bank`, `k_bank`) and sit in its state dict under their
own names, so the export needs no bank-specific layout: whoever writes it puts the
controller's fp32 masters, reassembled to full width, under those keys.

`load_export` is the only way eval code should get a model. It refuses an unknown
format, loads strictly -- so drift between the code that trained a run and today's
fails loudly instead of loading the wrong thing -- and by default reproduces the
numerics the run trained under.
"""

import contextlib
import datetime
import json
import os
import re
import shutil
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import torch
import torch.nn as nn
from hydra.utils import get_object, instantiate
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file, save_file

import resolver as _  # noqa: F401  side-effect import: registers OmegaConf resolvers
from src.core.utils import git_commit

EXPORT_FORMAT = "nano-export"
EXPORT_FORMAT_VERSION = 1

MODEL_FILE = "model.safetensors"
CONFIG_FILE = "config.yaml"
META_FILE = "meta.json"
TOKEN_COUNTS_FILE = "token_counts.pt"

# The attributes MemoryParallelController (src.core.memory_parallel._find_banks)
# takes banks from, in the order it walks them: q before k, module by module.
BANK_ATTRIBUTES = ("q_bank", "k_bank")

NUMERICS = ("as_trained", "fp32")

# The tokenize_fn targets the datasets ship, and the tokenizer each one loads.
_TOKENIZERS = {
    "src.core.datasets.gpt_neox_tokenize_fn": "EleutherAI/gpt-neox-20b",
    "src.core.datasets.gpt2_tokenize_fn": "gpt2",
}


def config_container(config) -> dict:
    """A plain, resolved dict of a run config, whatever form it arrived in."""
    if isinstance(config, DictConfig):
        return OmegaConf.to_container(config, resolve=True)
    return OmegaConf.to_container(OmegaConf.create(dict(config)), resolve=True)


def _import_targets(node) -> None:
    """Import every `_target_` a config node names, before any device context.

    A module imported for the first time inside `with torch.device(...)` runs its
    import-time torch calls under that device mode, and torch 2.7 then trips a
    circular import of torch._dynamo ("partially initialized module 'torch._dynamo'
    has no attribute 'disable'"). Tests never see it because pytest has imported the
    model code already; a fresh process (the converter CLI) does.
    """
    if isinstance(node, Mapping):
        target = node.get("_target_")
        if isinstance(target, str):
            get_object(target)
        for value in node.values():
            _import_targets(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            _import_targets(value)


def _instantiate_model(model_node, device):
    _import_targets(OmegaConf.to_container(model_node, resolve=True))
    with torch.device(device):
        return instantiate(model_node, _convert_="all")


def plain_model(config, device="meta") -> nn.Module:
    """The plain model a run config describes, built on `device`.

    `config` is the whole run config (a dict or a DictConfig); its `model` node is
    instantiated with nothing applied. On the meta device this costs no memory and is
    what the writers check names and shapes against.
    """
    cfg = OmegaConf.create(config_container(config))
    return _instantiate_model(cfg.model, device)


def bank_keys(model: nn.Module) -> list:
    """The state-dict keys of a plain model's Q/K banks, in controller order.

    The memory-parallel controller keeps its banks in a positional list, built by
    walking `model.modules()` and taking `q_bank` then `k_bank` from each module
    (`_find_banks`). `named_modules()` walks the same modules in the same order, so
    entry i here names the controller's bank i -- the mapping a v1 sidecar needs.
    """
    keys = []
    for name, module in model.named_modules():
        for attribute in BANK_ATTRIBUTES:
            if isinstance(getattr(module, attribute, None), nn.Embedding):
                prefix = f"{name}." if name else ""
                keys.append(f"{prefix}{attribute}.weight")
    return keys


def expected_tensors(model: nn.Module) -> dict:
    """key -> (shape, dtype) of a model's state dict."""
    return {
        key: (tuple(value.shape), value.dtype)
        for key, value in model.state_dict().items()
    }


def _listing(keys, limit=8):
    keys = sorted(keys)
    shown = ", ".join(keys[:limit])
    return shown + (f" (+{len(keys) - limit} more)" if len(keys) > limit else "")


def check_state_dict(state_dict: Mapping[str, torch.Tensor], expected: dict) -> None:
    """Raise unless `state_dict` has exactly the expected keys and shapes, in fp32.

    Floating-point tensors must be float32: the export holds the weights exactly as
    trained, and the masters and the backbone parameters are fp32. Other tensors keep
    the dtype the model declares.
    """
    missing = set(expected) - set(state_dict)
    extra = set(state_dict) - set(expected)
    if missing or extra:
        raise ValueError(
            "state dict does not match the plain model: "
            f"missing [{_listing(missing)}], unexpected [{_listing(extra)}]"
        )
    wrong_shape = [
        f"{key} {tuple(state_dict[key].shape)} != {shape}"
        for key, (shape, _) in expected.items()
        if tuple(state_dict[key].shape) != shape
    ]
    if wrong_shape:
        raise ValueError(f"wrong shapes: {_listing(wrong_shape)}")
    wrong_dtype = []
    for key, (_, dtype) in expected.items():
        want = torch.float32 if dtype.is_floating_point else dtype
        if state_dict[key].dtype != want:
            wrong_dtype.append(f"{key} {state_dict[key].dtype} != {want}")
    if wrong_dtype:
        raise ValueError(f"wrong dtypes: {_listing(wrong_dtype)}")


def tokenizer_name(config: Mapping[str, Any]) -> Optional[str]:
    try:
        target = config["trainer"]["train_dataloader"]["dataset"]["tokenize_fn"][
            "_target_"
        ]
    except (KeyError, TypeError):
        return None
    return _TOKENIZERS.get(target, target)


def distributed_kind(config: Mapping[str, Any]) -> Optional[str]:
    """`ddp`, `fsdp2`, `fsdp` or None, in the order setup_distributed_training
    dispatches on them (ddp is checked first)."""
    distributed = (config.get("trainer") or {}).get("distributed")
    if not distributed:
        return None
    for kind in ("ddp", "fsdp2", "fsdp"):
        if distributed.get(kind):
            return kind
    return None


def training_numerics(
    config: Mapping[str, Any],
    world_size: Optional[int],
    bank_compute_dtype: Optional[str] = None,
    cuda: bool = True,
) -> dict:
    """How a run computed, for `load_export(numerics="as_trained")`.

    What is recorded is what took effect, not what the config asked for: without
    CUDA, setup_distributed_training leaves the model unwrapped and the trainer's
    autocast is CUDA autocast, so a CPU run computed in fp32 whatever its config says.

    `bank_compute_dtype` is the memory-parallel controller's compute dtype when it is
    known (the trainer passes the controller's own). Otherwise it is derived the way
    main.build_memory_parallel_controller chose it: bf16 when the run computed in bf16
    on CUDA (FSDP2 or autocast_bf16), else fp32.
    """
    trainer = config.get("trainer") or {}
    kind = distributed_kind(config) if cuda else None
    autocast_bf16 = bool(trainer.get("autocast_bf16", False)) and cuda
    mem_parallel_size = trainer.get("mem_parallel_size") or None
    if mem_parallel_size and bank_compute_dtype is None:
        bf16_stack = cuda and (kind == "fsdp2" or autocast_bf16)
        bank_compute_dtype = "bfloat16" if bf16_stack else "float32"
    return {
        "device": "cuda" if cuda else "cpu",
        "world_size": world_size,
        "distributed": kind,
        "mem_parallel_size": mem_parallel_size,
        "autocast_bf16": autocast_bf16,
        "bank_compute_dtype": bank_compute_dtype if mem_parallel_size else None,
    }


def make_meta(
    *,
    config: Mapping[str, Any],
    created_by: str,
    step: int,
    n_steps: Optional[int],
    processed_tokens: Optional[int],
    final: bool,
    final_ce: Optional[float],
    wandb: Optional[dict],
    code_commit: Optional[str],
    numerics: dict,
    source: Optional[dict] = None,
) -> dict:
    common = config.get("common") or {}
    return {
        "format": EXPORT_FORMAT,
        "format_version": EXPORT_FORMAT_VERSION,
        "created_by": created_by,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "step": step,
        "n_steps": n_steps,
        "processed_tokens": processed_tokens,
        "final": final,
        "final_ce": final_ce,
        "wandb": wandb,
        "code_commit": code_commit,
        "training_numerics": numerics,
        "source": source or {},
        "dtype": "float32",
        "vocab_size": common.get("vocab_size"),
        "sequence_length": common.get("sequence_length"),
        "tokenizer": tokenizer_name(config),
    }


def _check_meta(meta: Mapping[str, Any]) -> None:
    if meta.get("format") != EXPORT_FORMAT:
        raise ValueError(f"not an export: format {meta.get('format')!r}")
    if meta.get("format_version") != EXPORT_FORMAT_VERSION:
        raise ValueError(
            f"export format_version {meta.get('format_version')!r} is not the "
            f"{EXPORT_FORMAT_VERSION} this code reads"
        )


def write_export(
    folder: str,
    state_dict: Mapping[str, torch.Tensor],
    config,
    meta: Mapping[str, Any],
    token_counts: Optional[str] = None,
    overwrite: bool = False,
) -> str:
    """Write an export to `folder`, atomically, after checking it.

    The state dict must match the plain model of `config` exactly (keys, shapes,
    fp32). Everything is written into `<folder>.tmp` and then renamed, so a
    half-written export never exists under its final name; a stale `.tmp` from an
    earlier attempt is removed first. `token_counts` is the path of a
    `token_counts.pt` to copy in.
    """
    config = config_container(config)
    _check_meta(meta)
    tensors = {
        key: value.detach().to("cpu").contiguous() for key, value in state_dict.items()
    }
    check_state_dict(tensors, expected_tensors(plain_model(config, "meta")))

    folder = os.path.abspath(folder)
    if os.path.exists(folder) and not overwrite:
        raise FileExistsError(f"export {folder} already exists")
    temporary = folder + ".tmp"
    if os.path.exists(temporary):
        shutil.rmtree(temporary)
    os.makedirs(temporary)
    save_file(
        tensors,
        os.path.join(temporary, MODEL_FILE),
        metadata={
            "format": EXPORT_FORMAT,
            "format_version": str(EXPORT_FORMAT_VERSION),
        },
    )
    with open(os.path.join(temporary, CONFIG_FILE), "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(config)))
    with open(os.path.join(temporary, META_FILE), "w", encoding="utf-8") as f:
        json.dump(dict(meta), f, indent=2)
    if token_counts is not None:
        shutil.copy2(token_counts, os.path.join(temporary, TOKEN_COUNTS_FILE))
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(os.path.dirname(folder), exist_ok=True)
    os.rename(temporary, folder)
    return folder


def read_meta(folder: str) -> dict:
    with open(os.path.join(folder, META_FILE), encoding="utf-8") as f:
        meta = json.load(f)
    _check_meta(meta)
    return meta


def read_config(folder: str) -> DictConfig:
    return OmegaConf.load(os.path.join(folder, CONFIG_FILE))


@dataclass
class LoadedExport:
    """A model loaded from an export, with what eval code needs to run it."""

    model: nn.Module
    config: DictConfig
    meta: dict
    numerics: str
    autocast_dtype: Optional[torch.dtype] = None

    def forward_context(self):
        """The context to run forwards in: autocast for runs that trained under it."""
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        device_type = next(self.model.parameters()).device.type
        return torch.autocast(device_type, dtype=self.autocast_dtype)


def _bank_embeddings(model: nn.Module):
    for module in model.modules():
        for attribute in BANK_ATTRIBUTES:
            bank = getattr(module, attribute, None)
            if isinstance(bank, nn.Embedding):
                yield bank


def load_export(
    folder: str,
    device="cpu",
    numerics: str = "as_trained",
    config: Optional[DictConfig] = None,
    prepare: Optional[Callable[[nn.Module], Any]] = None,
) -> LoadedExport:
    """Load an export into its plain model, in eval mode.

    numerics="as_trained" mirrors how the run computed: an FSDP2 run gets every
    parameter in bf16, as MixedPrecisionPolicy(param_dtype=bf16) gave it; an
    autocast_bf16 run keeps fp32 parameters and runs its forward under autocast, with
    the banks in the controller's compute dtype (autocast leaves an embedding gather
    alone, so the controller held them in bf16 itself). numerics="fp32" is everything
    in fp32, the reference.

    `config` replaces the export's own config: the same model built for a longer
    context, say (src/core/long_context.py). The weights still load strictly.
    `prepare(model)` runs right after the load and before the numerics are applied,
    so a change it makes to the weights is made in fp32.
    """
    if numerics not in NUMERICS:
        raise ValueError(f"numerics must be one of {NUMERICS}, got {numerics!r}")
    meta = read_meta(folder)
    if config is None:
        config = read_config(folder)
    model = _instantiate_model(config.model, device)
    state = load_file(os.path.join(folder, MODEL_FILE), device="cpu")
    model.load_state_dict(state, strict=True)
    del state
    if prepare is not None:
        prepare(model)

    autocast_dtype = None
    if numerics == "as_trained":
        trained = meta.get("training_numerics") or {}
        if trained.get("distributed") == "fsdp2":
            for parameter in model.parameters():
                parameter.data = parameter.data.to(torch.bfloat16)
        if trained.get("autocast_bf16"):
            autocast_dtype = torch.bfloat16
        if trained.get("bank_compute_dtype") == "bfloat16":
            for bank in _bank_embeddings(model):
                bank.weight.data = bank.weight.data.to(torch.bfloat16)
    model.eval()
    return LoadedExport(
        model=model,
        config=config,
        meta=meta,
        numerics=numerics,
        autocast_dtype=autocast_dtype,
    )


# ---------------------------------------------------------------------------
# The converter: a training checkpoint, in any layout written so far, to an export.
#
# documents/notes/ame_inference_plan.md, "The converter". The only code that knows
# the old layouts: a backbone in one torch.save file (1 GPU, DDP) or in DCP shards
# (FSDP2), and AME banks either inside the backbone (no memory-parallel controller)
# or in per-rank v1 sidecars -- a positional list of column slices.

LEGACY_MODEL_FILE = "__model_checkpoint_filename.pt"
LEGACY_TRAINING_STATE_FILE = "__training_state_filename.pt"
_V1_SIDECAR = re.compile(r"memory_parallel_rank(\d+)\.pt")
_V2_SIDECAR = re.compile(r"memory_parallel_slice(\d+)of(\d+)\.pt")
_STRIPPED_PREFIXES = ("module.", "_orig_mod.")
_STEP_FOLDER = re.compile(r"step_(\d+)")


def _save_config(config: Mapping[str, Any]) -> dict:
    return ((config.get("trainer") or {}).get("checkpoint") or {}).get("save") or {}


def _strip_prefixes(state: Mapping[str, torch.Tensor]):
    """Keys without a DDP (`module.`) or whole-model compile (`_orig_mod.`) prefix."""
    stripped, out = set(), {}
    for key, value in state.items():
        bare = key
        while True:
            prefix = next((p for p in _STRIPPED_PREFIXES if bare.startswith(p)), None)
            if prefix is None:
                break
            bare = bare[len(prefix) :]
            stripped.add(prefix)
        if bare in out:
            raise ValueError(f"two checkpoint keys reduce to {bare!r}")
        out[bare] = value
    return out, sorted(stripped)


def _read_dcp_model(checkpoint_dir: str) -> dict:
    """The model half of a DCP checkpoint TrainingState wrote, as full CPU tensors.

    Shapes and dtypes come from the checkpoint's own metadata, so the shards are
    reassembled at their global size whatever the GPU count that wrote them. No
    process group is needed: DCP loads in a single process when none exists.
    """
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    metadata = dcp.FileSystemReader(checkpoint_dir).read_metadata()
    prefix = "app.model."
    skeleton = {
        key[len(prefix) :]: torch.empty(tuple(item.size), dtype=item.properties.dtype)
        for key, item in metadata.state_dict_metadata.items()
        if key.startswith(prefix) and isinstance(item, TensorStorageMetadata)
    }
    if not skeleton:
        raise ValueError(f"no model tensors in the DCP checkpoint {checkpoint_dir}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="torch.distributed is disabled")
        dcp.load({"app": {"model": skeleton}}, checkpoint_id=checkpoint_dir)
    return skeleton


def _read_legacy_model(checkpoint_dir: str, filename: str) -> dict:
    path = os.path.join(checkpoint_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{checkpoint_dir} holds neither a DCP checkpoint (.metadata) nor {filename}"
        )
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)["model"]


def _sidecars(checkpoint_dir: str):
    names = sorted(os.listdir(checkpoint_dir))
    v1 = [n for n in names if _V1_SIDECAR.fullmatch(n)]
    v2 = [n for n in names if _V2_SIDECAR.fullmatch(n)]
    return v1, v2


def _v1_banks(checkpoint_dir: str, files, keys, expected):
    """Full-width banks from v1 sidecars, named by the controller's walk.

    Each file is one rank's `{"masters": [...], "mem_parallel_size", "mp_rank",
    "world_size", ...}`. Slices are concatenated in mp_rank order, which is the
    column order `ShardedBank.column_offset = mp_rank * slice_width` gives them.
    Checked before anything is used: one file per rank, every slice present, the
    sidecars agreeing on their layout, dp replicas of a slice identical, the bank
    count and every shape matching the plain model -- and afterwards, that the
    assembled banks split back into exactly the stored slices.
    """
    states = {
        name: torch.load(
            os.path.join(checkpoint_dir, name),
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
        for name in files
    }
    layouts = {(s["mem_parallel_size"], s.get("world_size")) for s in states.values()}
    if len(layouts) != 1:
        raise ValueError(f"the sidecars disagree on their layout: {sorted(layouts)}")
    mp_size, world_size = layouts.pop()
    if world_size is not None and len(files) != world_size:
        raise ValueError(
            f"{len(files)} sidecars in {checkpoint_dir}, but they were written at "
            f"world_size {world_size}: one per rank is required"
        )
    by_slice = {}
    for name in files:
        by_slice.setdefault(states[name]["mp_rank"], []).append(name)
    if sorted(by_slice) != list(range(mp_size)):
        raise ValueError(
            f"slices {sorted(by_slice)} present, mem_parallel_size {mp_size} needs "
            f"0..{mp_size - 1}"
        )
    chosen = [states[by_slice[r][0]]["masters"] for r in range(mp_size)]
    counts = {len(masters) for masters in chosen}
    if counts != {len(keys)}:
        raise ValueError(
            f"the sidecars hold {sorted(counts)} banks, the plain model has {len(keys)}"
        )
    for r in range(mp_size):
        for name in by_slice[r][1:]:
            replica = states[name]["masters"]
            if not all(torch.equal(a, b) for a, b in zip(replica, chosen[r])):
                raise ValueError(
                    f"{name} is a replica of slice {r} but differs from it"
                )
    banks = {}
    for i, key in enumerate(keys):
        full = torch.cat([chosen[r][i] for r in range(mp_size)], dim=1)
        if tuple(full.shape) != expected[key][0]:
            raise ValueError(
                f"bank {i} assembles to {tuple(full.shape)}, but {key} is "
                f"{expected[key][0]}"
            )
        width = full.shape[1] // mp_size
        for r in range(mp_size):
            if not torch.equal(full[:, r * width : (r + 1) * width], chosen[r][i]):
                raise ValueError(f"bank {i} does not split back into slice {r}")
        banks[key] = full
    return banks, {"mem_parallel_size": mp_size, "world_size": world_size}


def _locate(checkpoint_dir: str, config):
    """(exp dir, [job id, task id] or [], step folder) for a checkpoint at
    `<exp dir>/<save.path>/<job id>/<task id>/step_<s>` -- or at
    `<exp dir>/<save.path>/step_<s>` for a run outside a Slurm array, where
    get_full_checkpoint_path adds no ids. None when the path has neither shape."""
    save_path = _save_config(config_container(config)).get("path")
    if not save_path or os.path.isabs(save_path):
        return None
    parts = os.path.normpath(os.path.abspath(checkpoint_dir)).split(os.sep)
    if not _STEP_FOLDER.fullmatch(parts[-1]):
        return None
    save_parts = os.path.normpath(save_path).split(os.sep)
    for n_ids in (2, 0):
        ids = parts[len(parts) - 1 - n_ids : len(parts) - 1]
        head = parts[: len(parts) - 1 - n_ids]
        if not all(part.isdigit() for part in ids):
            continue
        if len(head) > len(save_parts) and head[-len(save_parts) :] == save_parts:
            return os.sep.join(head[: -len(save_parts)]), ids, parts[-1]
    return None


def default_export_dir(checkpoint_dir: str, config) -> Optional[str]:
    """`<exp dir>/export/<job id>/<task id>/step_<s>`: the export of the checkpoint
    at `<exp dir>/<save.path>/<job id>/<task id>/step_<s>`, in the run's experiment
    dir. Runs on entropy save to a node's own disk, under an absolute save.path: their
    export goes there too, to `<save.path>/export/<job id>/<task id>/step_<s>`. None
    when the checkpoint is at neither path."""
    located = _locate(checkpoint_dir, config)
    if located is not None:
        exp_dir, ids, step_folder = located
        return os.path.join(exp_dir, "export", *ids, step_folder)
    save_path = _save_config(config_container(config)).get("path")
    if save_path and os.path.isabs(save_path):
        *ids, step_folder = os.path.relpath(checkpoint_dir, save_path).split(os.sep)
        if (
            _STEP_FOLDER.fullmatch(step_folder)
            and len(ids) in (0, 2)
            and all(part.isdigit() for part in ids)
        ):
            return os.path.join(save_path, "export", *ids, step_folder)
    return None


def wandb_ids(path: str) -> dict:
    entity, project, run_id = path.split("/")
    return {"entity": entity, "project": project, "run_id": run_id}


def logged_final_ce(summary) -> Optional[float]:
    """WandbLogger files every metric under `steps/` and `tokens/`, so a run's
    final_ce sits in its summary as `steps/final_ce`."""
    for key in ("final_ce", "steps/final_ce"):
        value = summary.get(key)
        if value is not None:
            return float(value)
    return None


def from_wandb(path: str):
    """(config, final_ce, wandb ids) of a W&B run `entity/project/run_id`."""
    import wandb

    run = wandb.Api().run(path)
    config = {key: value for key, value in run.config.items() if key != "_wandb"}
    return config, logged_final_ce(run.summary), wandb_ids(path)


def _verify_written(folder: str, state: Mapping[str, torch.Tensor]) -> None:
    """Every tensor in the written file equals its source, bitwise."""
    from safetensors import safe_open

    with safe_open(os.path.join(folder, MODEL_FILE), framework="pt") as written:
        if set(written.keys()) != set(state):
            raise RuntimeError(f"{folder}: the written keys differ from the source")
        for key, value in state.items():
            if not torch.equal(written.get_tensor(key), value.to("cpu")):
                raise RuntimeError(f"{folder}: {key} differs from its source")


def convert_checkpoint(
    checkpoint_dir: str,
    config,
    out: Optional[str] = None,
    *,
    final_ce: Optional[float] = None,
    wandb: Optional[dict] = None,
    code_commit: Optional[str] = None,
    world_size: Optional[int] = None,
    numerics: Optional[dict] = None,
    config_from: Optional[str] = None,
    cuda: bool = True,
    overwrite: bool = False,
) -> str:
    """Write the export of a training checkpoint; return its folder.

    `checkpoint_dir` is a `step_<s>` folder and `config` the run's resolved config
    (from W&B, or a file). Nothing in the source is modified. `cuda` says whether
    the run trained on CUDA, which decides the bank compute dtype main.py chose
    when `numerics` is not given.
    """
    config = config_container(config)
    checkpoint_dir = os.path.abspath(checkpoint_dir)
    model = plain_model(config, "meta")
    expected = expected_tensors(model)
    keys = bank_keys(model)

    if os.path.exists(os.path.join(checkpoint_dir, ".metadata")):
        backbone, backbone_layout = _read_dcp_model(checkpoint_dir), "dcp"
    else:
        filename = (
            _save_config(config).get("model_checkpoint_filename") or LEGACY_MODEL_FILE
        )
        backbone = _read_legacy_model(checkpoint_dir, filename)
        backbone_layout = "torch_save"
    backbone, stripped = _strip_prefixes(backbone)

    v1, v2 = _sidecars(checkpoint_dir)
    if v1 and v2:
        raise ValueError(f"{checkpoint_dir} holds both v1 and v2 bank sidecars")
    layout = {}
    if v1 or v2:
        inside = [key for key in keys if key in backbone]
        if inside:
            raise ValueError(
                f"banks both in the backbone and in sidecars: {_listing(inside)}"
            )
        if v2:
            banks, layout = _v2_banks(checkpoint_dir, v2, keys, expected)
            sidecars = "v2"
        else:
            banks, layout = _v1_banks(checkpoint_dir, v1, keys, expected)
            sidecars = "v1"
    else:
        banks, sidecars = {}, "none"
    state = {**backbone, **banks}

    training_state_path = os.path.join(
        checkpoint_dir,
        _save_config(config).get("training_state_filename")
        or LEGACY_TRAINING_STATE_FILE,
    )
    training_state = (
        torch.load(training_state_path, weights_only=False)
        if os.path.exists(training_state_path)
        else {}
    )
    match = _STEP_FOLDER.fullmatch(os.path.basename(checkpoint_dir))
    if match:
        step = int(match.group(1))
    elif "next_step" in training_state:
        step = training_state["next_step"] - 1
    else:
        raise ValueError(f"cannot tell which step {checkpoint_dir} was saved at")
    n_steps = (config.get("trainer") or {}).get("n_steps")
    world = world_size or layout.get("world_size") or config.get("world_size")
    if wandb is None and training_state.get("run_id"):
        wandb = {"run_id": training_state["run_id"]}

    if out is None:
        out = default_export_dir(checkpoint_dir, config)
        if out is None:
            raise ValueError(
                f"{checkpoint_dir} is not at <exp dir>/<save.path>/<job>/<task>/"
                "step_<s>, so there is no default export folder: pass out"
            )
    out = os.path.abspath(out)
    if code_commit is None:
        # The experiment dir is a shallow clone of the run's snapshot branch.
        located = _locate(checkpoint_dir, config)
        code_commit = git_commit(located[0]) if located else None

    meta = make_meta(
        config=config,
        created_by="convert_checkpoint",
        step=step,
        n_steps=n_steps,
        processed_tokens=training_state.get("processed_tokens"),
        final=n_steps is not None and step == n_steps - 1,
        final_ce=final_ce,
        wandb=wandb,
        code_commit=code_commit,
        numerics=numerics or training_numerics(config, world, cuda=cuda),
        source={
            "checkpoint": checkpoint_dir,
            "backbone_layout": backbone_layout,
            "sidecars": sidecars,
            "stripped_prefixes": stripped,
            "config_from": config_from,
        },
    )
    counts = os.path.join(checkpoint_dir, TOKEN_COUNTS_FILE)
    folder = write_export(
        out,
        state,
        config,
        meta,
        token_counts=counts if os.path.exists(counts) else None,
        overwrite=overwrite,
    )
    _verify_written(folder, state)
    return folder


def _v2_banks(checkpoint_dir, files, keys, expected):
    """Full-width banks from v2 sidecars: one file per column slice, every bank's
    state under its own name with its column offset (memory_parallel.py, T2).

    Names are authoritative here, so unlike v1 a mapping error cannot pass
    unnoticed: the set of names must equal the plain model's banks, and the slices
    of each bank must tile its width exactly.
    """
    states = {}
    for name in files:
        index, mp_size = (int(g) for g in _V2_SIDECAR.fullmatch(name).groups())
        state = torch.load(
            os.path.join(checkpoint_dir, name),
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
        if (
            state.get("format_version") != 2
            or state["slice"] != index
            or state["mp_size"] != mp_size
        ):
            raise ValueError(f"{name}: its contents do not match its name")
        states[index] = state
    sizes = {state["mp_size"] for state in states.values()}
    if len(sizes) != 1 or sorted(states) != list(range(next(iter(sizes)))):
        raise ValueError(
            f"{checkpoint_dir}: the v2 sidecars are not one complete set of slices "
            f"({sorted(files)})"
        )
    mp_size = sizes.pop()
    names = set(states[0]["banks"])
    if any(set(state["banks"]) != names for state in states.values()):
        raise ValueError(f"{checkpoint_dir}: the slices name different banks")
    if names != set(keys):
        raise ValueError(
            "the sidecars' banks are not the plain model's: missing "
            f"[{_listing(set(keys) - names)}], unexpected [{_listing(names - set(keys))}]"
        )
    banks = {}
    for key in keys:
        entries = sorted(
            (states[index]["banks"][key] for index in range(mp_size)),
            key=lambda entry: entry["column_offset"],
        )
        offset = 0
        for entry in entries:
            if entry["column_offset"] != offset:
                raise ValueError(f"{key}: the slices do not tile its columns")
            offset += entry["slice_width"]
        full = torch.cat([entry["master"] for entry in entries], dim=1)
        if offset != entries[0]["width"] or tuple(full.shape) != expected[key][0]:
            raise ValueError(
                f"{key} assembles to {tuple(full.shape)}, the plain model has "
                f"{expected[key][0]}"
            )
        banks[key] = full
    return banks, {"mem_parallel_size": mp_size, "world_size": states[0]["world_size"]}


# ---------------------------------------------------------------------------
# The trainer's export (T4): written once, after the final checkpoint.


def gather_export_state(model: nn.Module, controller=None) -> Optional[dict]:
    """The trained model as an export's tensors: on rank 0, None on the others.

    A collective -- every rank calls it. The backbone comes from
    `get_model_state_dict(full_state_dict=True, cpu_offload=True)`: FSDP2's
    shards are gathered to rank 0 (in the fp32 they are kept in, not the bf16
    they compute in), and DDP's `module.` is dropped. The memory-parallel banks
    are absent from that state dict (`ShardedBank`), so each bank's fp32 master is
    gathered to rank 0 from the ranks of its memory-parallel group, one bank at a
    time, and its slices are concatenated by column -- the group is ranks
    0..mp-1, and rank r holds the columns from r * slice_width. Other groups hold
    replicas and send nothing.
    """
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    backbone = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    rank = dist.get_rank() if dist.is_initialized() else 0
    banks = {}
    for bank in controller.banks if controller is not None else ():
        if bank.master is None:
            raise RuntimeError(f"{bank.fqn}: no fp32 master to export")
        if controller.mp_size == 1:
            if rank == 0:
                banks[bank.fqn] = bank.master.detach().to("cpu", copy=True)
            continue
        if rank >= controller.mp_size:
            continue
        master = bank.master.detach().contiguous()
        slices = (
            [torch.empty_like(master) for _ in range(controller.mp_size)]
            if rank == 0
            else None
        )
        dist.gather(master, slices, dst=0, group=controller.mp_group)
        if rank == 0:
            banks[bank.fqn] = torch.cat([s.to("cpu") for s in slices], dim=1)
    if rank != 0:
        return None
    state, _ = _strip_prefixes(backbone)
    state = {key: value.detach().to("cpu") for key, value in state.items()}
    overlap = set(state) & set(banks)
    if overlap:
        raise ValueError(
            f"banks both in the backbone and gathered: {_listing(overlap)}"
        )
    return {**state, **banks}


def export_meta_from_checkpoint(
    config, manifest: Mapping[str, Any], checkpoint_folder: str
) -> dict:
    """An export's meta from the manifest of the checkpoint it was written from:
    where in training it is, the run, and how the run computed (the layout that
    wrote the checkpoint, which is the layout it trained at)."""
    layout = manifest.get("layout") or {}
    computed = manifest.get("training_numerics") or {}
    wandb = dict(manifest["wandb"]) if manifest.get("wandb") else None
    if wandb is not None:
        wandb.pop("step", None)
    return make_meta(
        config=config_container(config),
        created_by="trainer",
        step=manifest["step"],
        n_steps=manifest.get("n_steps"),
        processed_tokens=manifest.get("processed_tokens"),
        final=bool(manifest.get("final")),
        final_ce=manifest.get("final_ce"),
        wandb=wandb,
        code_commit=manifest.get("code_commit"),
        numerics={
            "device": computed.get("device"),
            "world_size": layout.get("world_size"),
            "distributed": layout.get("distributed"),
            "mem_parallel_size": layout.get("mem_parallel_size"),
            "autocast_bf16": bool(computed.get("autocast_bf16")),
            "bank_compute_dtype": computed.get("bank_compute_dtype"),
        },
        source={"checkpoint": os.path.abspath(checkpoint_folder)},
    )


def run_export_dirs(export_path: str) -> list:
    """Every export folder of this run: `<export_path>/*/<task>/step_*` for a Slurm
    array task (across job ids, as for checkpoints), else `<export_path>/step_*`."""
    import glob

    task = os.getenv("SLURM_ARRAY_TASK_ID")
    if task and os.getenv("SLURM_JOB_ID"):
        pattern = os.path.join(export_path, "*", task, "step_*")
    else:
        pattern = os.path.join(export_path, "step_*")
    return sorted(
        f for f in glob.glob(pattern) if _STEP_FOLDER.fullmatch(os.path.basename(f))
    )


def find_export(export_path: str, checkpoint_folder: str) -> Optional[str]:
    """This run's export of `checkpoint_folder`, if one was written."""
    wanted = os.path.abspath(checkpoint_folder)
    for folder in run_export_dirs(export_path):
        try:
            meta = read_meta(folder)
        except (OSError, ValueError):
            continue
        if (meta.get("source") or {}).get("checkpoint") == wanted:
            return folder
    return None


def write_trainer_export(
    folder: str,
    state: Mapping[str, torch.Tensor],
    config,
    manifest: Mapping[str, Any],
    checkpoint_folder: str,
) -> str:
    """Rank 0's half of the trainer's export: check, write, copy the token counts
    in from the checkpoint, and read the file back to compare it bitwise."""
    meta = export_meta_from_checkpoint(config, manifest, checkpoint_folder)
    counts = os.path.join(checkpoint_folder, TOKEN_COUNTS_FILE)
    folder = write_export(
        folder,
        state,
        config,
        meta,
        token_counts=counts if os.path.exists(counts) else None,
        overwrite=True,
    )
    _verify_written(folder, state)
    return folder
