"""Real checkpoints for the converter and format tests.

documents/notes/ame_inference_plan.md, P0 step 3. Each fixture trains a tiny h4 model
for a few optimizer steps and saves it one of two ways:

- `legacy=False`: through `Trainer.save_checkpoint` itself, borrowed by a stub the way
  tests/test_trainer_save_types.py borrows the validator, so the files on disk are
  exactly the ones a training job writes today.
- `legacy=True`: through `save_legacy`, the save path as it was before T2 and T3 --
  the layout every checkpoint written so far has:

      single process   torch.save backbone (+ memory_parallel_rank0.pt for AME banks)
      4 gloo ranks     DDP: torch.save backbone from rank 0 + one v1 sidecar per rank
                       FSDP2: DCP shards + one v1 sidecar per rank

Each writes the trained model's logits on fixed ids beside the checkpoint, so a test
can demand that the converted export computes exactly the same function.
"""

import os
import traceback

import torch
import torch.distributed as dist
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.core import export as ex
from src.core.checkpointing import step_checkpoint_path
from src.core.memory_parallel import MemoryParallelController
from src.core.metric_loggers import AveDiffMetric, AveMetric
from src.core.model import parameter_groups
from src.core.trainer import Trainer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = 96
SEQ = 16
STEPS = 3
GA = 2
LR = 1e-2
# The attention gates (src/core/attention_gates.py; on in AME since recipe v5, ame_main
# 8d247d2a): plain Linears after every other parameter of their layer. AME with both A
# (v5's Aelem_sig) and B, so a fixture holds both gates' weights; the dense attention
# with A, its gate option.
AME_GATES = (
    "++common.attention.ame={read_gate: elementwise, output_gate: elementwise, "
    "gate_activation: sigmoid}",
)
DENSE_GATE = (
    "++common.attention.gqa={read_gate: elementwise, gate_activation: sigmoid}",
)
SAVE = {
    "type": "nano",
    "interval": -1,
    "model_checkpoint_filename": "__model_checkpoint_filename.pt",
    "training_state_filename": "__training_state_filename.pt",
}


def h4_config(attention="ame", overrides=(), n_steps=STEPS, save_path="checkpoint"):
    """A full, resolved run config: the tiny h4 stack plus the trainer keys the
    checkpoint code reads."""
    extra = [f"common.attention.type={attention}"] if attention else []
    with initialize_config_dir(
        version_base=None,
        config_dir=os.path.join(REPO_ROOT, "configs", "_model", "h_balanced"),
    ):
        cfg = compose(
            config_name="h4",
            overrides=[
                f"common.sequence_length={SEQ}",
                f"common.vocab_size={VOCAB}",
                *extra,
                *overrides,
            ],
        )
    config = OmegaConf.to_container(cfg, resolve=True)
    config["trainer"] = {
        "n_steps": n_steps,
        "checkpoint": {"save": {**SAVE, "path": save_path}},
    }
    return config


def build(config, seed=0):
    torch.manual_seed(seed)
    return ex.plain_model(config, "cpu")


def probe_ids(batch=2, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, SEQ), generator=generator)


def batches(rank=0, n=STEPS * GA, batch=2):
    generator = torch.Generator().manual_seed(100 + rank)
    return [
        torch.randint(0, VOCAB, (batch, SEQ), generator=generator) for _ in range(n)
    ]


def train_steps(model, banks, data, steps=STEPS, lr=LR):
    """Trainer.train's optimizer section, in miniature: backbone AdamW in the same
    parameter groups main.py builds, the controller's hooks where the trainer calls
    them. Returns the optimizer and scheduler, which the save code writes too."""
    ignored = banks.ignored_parameters() if banks is not None else None
    optimizer = torch.optim.AdamW(
        parameter_groups(model, 0.1, exclude=ignored, lr=lr, bank_lr_ratio=1.0),
        lr=lr,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    if banks is not None:
        banks.build_optimizer(lr=lr, weight_decay=0.0)
    model.train()
    for step in range(steps):
        if banks is not None:
            banks.materialize()
        for i in range(GA):
            ids = data[step * GA + i]
            logits = model(ids)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1)
            )
            (loss / GA).backward()
        if banks is not None:
            banks.reduce()
        optimizer.step()
        optimizer.zero_grad()
        if banks is not None:
            banks.step(lr=optimizer.param_groups[0]["lr"])
            banks.zero_grad()
        scheduler.step()
    model.eval()
    return optimizer, scheduler


def save_like_trainer(
    model,
    optimizer,
    scheduler,
    banks,
    save_path,
    step,
    tokens=0,
    config=None,
    n_steps=STEPS,
):
    """Trainer.save_checkpoint, run for real on a stub carrying what it reads."""

    class Stub:
        SUPPORTED_SAVE_TYPES = Trainer.SUPPORTED_SAVE_TYPES
        FINAL_ONLY_SAVE_TYPES = Trainer.FINAL_ONLY_SAVE_TYPES
        _validate_save_type = Trainer._validate_save_type
        _save_token_counts = Trainer._save_token_counts
        _checkpoint_meta = Trainer._checkpoint_meta
        _distributed_kind = Trainer._distributed_kind
        _trainer_state = Trainer._trainer_state
        _write_final_export = Trainer._write_final_export
        save_checkpoint = Trainer.save_checkpoint

    stub = Stub()
    stub.checkpoint = OmegaConf.create({"save": {**SAVE, "path": save_path}})
    stub.step = step
    stub.n_steps = n_steps
    stub.model = model
    stub.optimizer = optimizer
    stub.scheduler = scheduler
    stub._banks = banks
    stub.processed_tokens = tokens
    stub.metric_logger = None
    stub._token_occurrences = None
    stub.run_config = config
    stub.code_commit = None
    stub.autocast_bf16 = False
    stub.device = next(model.parameters()).device
    stub.loss_averaged_100 = AveMetric(100, "100/train/loss")
    stub.time_diff_averaged_100 = AveDiffMetric(100, "100/time", 0.0)
    stub.save_checkpoint()
    return step_checkpoint_path(save_path, step)


def save_legacy(model, optimizer, scheduler, banks, save_path, step, tokens=0):
    """Trainer.save_checkpoint as it was before T2 and T3 (up to ame_main e5ab45cb):
    DCP for an FSDP2 model and a rank-0 torch.save file otherwise, a v1 sidecar from
    every rank, the training state from rank 0. Kept so the converter stays tested
    against the layout every existing checkpoint has."""
    from src.core.checkpointing import TrainingState, save_training_state

    import torch.distributed.checkpoint as dcp

    folder = step_checkpoint_path(save_path, step)
    rank = int(os.environ.get("RANK", "0"))
    if model.__module__ == "torch.distributed.fsdp._fully_shard._fully_shard":
        dcp.save(
            {"app": TrainingState(model, optimizer, scheduler)}, checkpoint_id=folder
        )
    elif rank == 0:
        os.makedirs(folder, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "optim": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            os.path.join(folder, SAVE["model_checkpoint_filename"]),
        )
    if banks is not None:
        os.makedirs(folder, exist_ok=True)
        torch.save(
            banks.state_dict(),
            os.path.join(folder, banks.SIDECAR.format(rank=banks.rank)),
        )
    if rank == 0:
        save_training_state(
            OmegaConf.create({**SAVE, "path": save_path}), step, tokens, None
        )
    if dist.is_initialized():
        dist.barrier()
    return folder


def write_single_process(
    root, attention="ame", mem_parallel=True, legacy=True, overrides=()
):
    """The 1-GPU layout: plain model, controller at mp=1 (or none). `overrides`
    change the model, e.g. AME_GATES."""
    os.environ["RANK"] = "0"
    config = h4_config(attention, overrides, save_path=os.path.join(root, "checkpoint"))
    model = build(config)
    banks = (
        MemoryParallelController(model, 1, compute_dtype=torch.float32)
        if mem_parallel
        else None
    )
    optimizer, scheduler = train_steps(model, banks, batches())
    save_path = config["trainer"]["checkpoint"]["save"]["path"]
    if legacy:
        folder = save_legacy(
            model, optimizer, scheduler, banks, save_path, STEPS - 1, tokens=1234
        )
    else:
        folder = save_like_trainer(
            model,
            optimizer,
            scheduler,
            banks,
            save_path,
            STEPS - 1,
            tokens=1234,
            config=config,
        )
    with torch.no_grad():
        logits = model(probe_ids())
    return {"folder": folder, "config": config, "logits": logits}


def multi_rank_worker(
    rank, world_size, port, kind, mp_size, root, legacy=True, overrides=()
):
    """One rank of a 4-rank fixture: DDP or FSDP2 backbone, banks at `mp_size`."""
    out = os.path.join(root, "reference.pt")
    try:
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
            LOCAL_RANK=str(rank),
        )
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        config = h4_config("ame", overrides, save_path=os.path.join(root, "checkpoint"))
        model = build(config)
        banks = MemoryParallelController(model, mp_size, compute_dtype=torch.float32)
        ignored = banks.ignored_parameters()
        if kind == "ddp":
            from torch.nn.parallel import DistributedDataParallel as DDP

            names = [n for n, p in model.named_parameters() if p in ignored]
            DDP._set_params_and_buffers_to_ignore_for_model(model, names)
            wrapped = DDP(model)
        elif kind == "fsdp2":
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            mesh = init_device_mesh("cpu", (world_size,))
            for block in model.encoder.blocks:
                fully_shard(block, mesh=mesh, ignored_params=ignored)
            fully_shard(model, mesh=mesh, ignored_params=ignored)
            wrapped = model
        else:
            raise ValueError(kind)
        optimizer, scheduler = train_steps(wrapped, banks, batches(rank))
        save_path = config["trainer"]["checkpoint"]["save"]["path"]
        if legacy:
            folder = save_legacy(
                wrapped, optimizer, scheduler, banks, save_path, STEPS - 1, 1234
            )
        else:
            folder = save_like_trainer(
                wrapped,
                optimizer,
                scheduler,
                banks,
                save_path,
                STEPS - 1,
                tokens=1234,
                config=config,
            )
        with torch.no_grad():
            logits = wrapped(probe_ids())
        dist.barrier()
        if rank == 0:
            torch.save(
                {"status": "ok", "folder": folder, "config": config, "logits": logits},
                out,
            )
    except Exception:  # noqa: BLE001 -- reported to the parent through the file
        if rank == 0 or not os.path.exists(out):
            torch.save({"status": "error", "message": traceback.format_exc()}, out)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def write_multi_rank(root, kind, mp_size, world_size=4, legacy=True, overrides=()):
    from conftest import spawn_on_free_port

    os.makedirs(root, exist_ok=True)
    spawn_on_free_port(
        multi_rank_worker,
        lambda port: (
            world_size,
            port,
            kind,
            mp_size,
            root,
            legacy,
            tuple(overrides),
        ),
        world_size,
    )
    payload = torch.load(os.path.join(root, "reference.pt"), weights_only=False)
    if payload["status"] != "ok":
        raise RuntimeError(payload["message"])
    return payload
