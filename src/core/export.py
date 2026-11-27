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
import shutil
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file, save_file

import resolver as _  # noqa: F401  side-effect import: registers OmegaConf resolvers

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


def plain_model(config, device="meta") -> nn.Module:
    """The plain model a run config describes, built on `device`.

    `config` is the whole run config (a dict or a DictConfig); its `model` node is
    instantiated with nothing applied. On the meta device this costs no memory and is
    what the writers check names and shapes against.
    """
    cfg = OmegaConf.create(config_container(config))
    with torch.device(device):
        return instantiate(cfg.model, _convert_="all")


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

    `bank_compute_dtype` is the memory-parallel controller's compute dtype when it is
    known (the trainer passes the controller's own). Otherwise it is derived the way
    main.build_memory_parallel_controller chose it: bf16 when the run computed in bf16
    on CUDA (FSDP2 or autocast_bf16), else fp32.
    """
    trainer = config.get("trainer") or {}
    kind = distributed_kind(config)
    autocast_bf16 = bool(trainer.get("autocast_bf16", False))
    mem_parallel_size = trainer.get("mem_parallel_size") or None
    if mem_parallel_size and bank_compute_dtype is None:
        bf16_stack = cuda and (kind == "fsdp2" or autocast_bf16)
        bank_compute_dtype = "bfloat16" if bf16_stack else "float32"
    return {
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
    folder: str, device="cpu", numerics: str = "as_trained"
) -> LoadedExport:
    """Load an export into its plain model, in eval mode.

    numerics="as_trained" mirrors how the run computed: an FSDP2 run gets every
    parameter in bf16, as MixedPrecisionPolicy(param_dtype=bf16) gave it; an
    autocast_bf16 run keeps fp32 parameters and runs its forward under autocast, with
    the banks in the controller's compute dtype (autocast leaves an embedding gather
    alone, so the controller held them in bf16 itself). numerics="fp32" is everything
    in fp32, the reference.
    """
    if numerics not in NUMERICS:
        raise ValueError(f"numerics must be one of {NUMERICS}, got {numerics!r}")
    meta = read_meta(folder)
    config = read_config(folder)
    with torch.device(device):
        model = instantiate(config.model, _convert_="all")
    state = load_file(os.path.join(folder, MODEL_FILE), device="cpu")
    model.load_state_dict(state, strict=True)
    del state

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
