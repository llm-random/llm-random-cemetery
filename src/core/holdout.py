"""Holdout cross-entropy of an export, computed the way Trainer.final_eval computes it.

documents/notes/ame_inference_plan.md, P0 step 4. Two numbers per export:

- `final_ce_as_logged`: the trainer's own arithmetic, replayed. Each rank's batch is
  cut into `gradient_accumulation_steps` chunks; each chunk's mean loss comes out of
  the trainer's loss code in the logits' dtype (bf16 when the run computed in bf16),
  is divided by the accumulation steps and summed in that dtype; the ranks' values
  are summed and divided by the world size; and the batches are averaged in float64,
  weighted by their size. That is why a logged final_ce is bf16-quantized, and
  replaying it is how an export is checked against its run's logged number.
- `holdout_ce`: the plain per-token mean in float64 from fp32 logits -- the better
  number for comparing models.

Both read the same samples as the run did: the eval dataloader is built from the
export's own config, as a single process. A rank's share of a global batch is its
`world_size_independent` stride, `batch[r::world_size]`.
"""

import itertools
import os
from typing import Optional

import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.core.export import LoadedExport
from src.core.trainer import Trainer


class _LossPath:
    """The trainer's forward and loss code, borrowed rather than copied, so the
    replayed number is computed by the code that computed the logged one."""

    _forward_ctx = Trainer._forward_ctx
    _loss_ctx = Trainer._loss_ctx
    _forward_loss = Trainer._forward_loss
    _cross_entropy = staticmethod(Trainer._cross_entropy)


def _loss_path(loaded: LoadedExport) -> _LossPath:
    trainer = loaded.config.get("trainer") or {}
    path = _LossPath()
    path.model = loaded.model
    path.autocast_bf16 = loaded.autocast_dtype is not None
    path.fused_linear_ce = bool(trainer.get("fused_linear_ce", False))
    path.fused_ce_chunk_size = trainer.get("fused_ce_chunk_size", None)
    path.compile_ce = False
    path._ce_fn = None
    return path


def eval_loader(config, eval_path: Optional[str] = None, max_samples=None):
    """The run's eval dataloader, built as one process."""
    node = OmegaConf.to_container(config.trainer.eval_dataloader, resolve=True)
    if eval_path is not None:
        node["dataset"]["path"] = eval_path
    if max_samples is not None:
        node["dataset"]["max_samples"] = max_samples
    saved = {key: os.environ.get(key) for key in ("RANK", "WORLD_SIZE")}
    os.environ.update(RANK="0", WORLD_SIZE="1")
    try:
        return instantiate(OmegaConf.create(node), _convert_="all")
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def holdout_ce(
    loaded: LoadedExport,
    eval_path: Optional[str] = None,
    max_samples: Optional[int] = None,
    world_size: Optional[int] = None,
    gradient_accumulation_steps: Optional[int] = None,
) -> dict:
    config = loaded.config
    trained = loaded.meta.get("training_numerics") or {}
    world = int(world_size or trained.get("world_size") or 1)
    accumulation = int(
        gradient_accumulation_steps
        or config.trainer.get("gradient_accumulation_steps", 1)
    )
    path = _loss_path(loaded)
    model = loaded.model
    device = next(model.parameters()).device

    loader = eval_loader(config, eval_path, max_samples)
    batches = iter(loader)
    capped = getattr(loader.dataset, "max_samples", None) is not None
    if not capped:
        # As final_eval: an uncapped stream never ends, so read the periodic
        # eval's budget.
        batches = itertools.islice(batches, config.trainer.get("n_eval_steps", 1))

    logged_sum, logged_n, skipped = 0.0, 0, 0
    token_loss = torch.zeros((), dtype=torch.float64)
    tokens = 0
    model.eval()
    with torch.no_grad():
        for batch in batches:
            shares = [batch[r::world] for r in range(world)]
            if any(share.shape[0] % accumulation for share in shares):
                skipped += batch.shape[0]
                continue
            rank_values = []
            for share in shares:
                chunk_values = []
                for chunk in share.chunk(accumulation):
                    chunk = chunk.to(device)
                    input_ids = chunk[:, :-1].contiguous()
                    target_ids = chunk[:, 1:].contiguous()
                    with path._forward_ctx():
                        logits = model(input_ids)
                    if path.fused_linear_ce:
                        with path._forward_ctx():
                            loss = path._forward_loss(input_ids, target_ids)
                    else:
                        with path._loss_ctx():
                            loss = path._cross_entropy(logits, target_ids)
                    chunk_values.append(loss / accumulation)
                    token_loss += (
                        F.cross_entropy(
                            logits.float().flatten(0, -2),
                            target_ids.reshape(-1).long(),
                            reduction="sum",
                        )
                        .double()
                        .cpu()
                    )
                    tokens += target_ids.numel()
                rank_values.append(torch.stack(chunk_values).sum())
            value = torch.stack(rank_values).sum() / world
            logged_sum += value.double().item() * batch.shape[0]
            logged_n += batch.shape[0]

    if logged_n == 0:
        raise ValueError("the eval set produced no batches")
    return {
        "final_ce_as_logged": logged_sum / logged_n,
        "holdout_ce": (token_loss / tokens).item(),
        "samples": logged_n,
        "tokens": tokens,
        "skipped_samples": skipped,
        "capped": capped,
        "world_size_replayed": world,
        "gradient_accumulation_steps": accumulation,
        "numerics": loaded.numerics,
    }
