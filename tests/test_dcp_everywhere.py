"""T3: every `nano` save through DCP; loading dispatches on what is on disk.

documents/notes/ame_inference_plan.md, P0 step 8. A checkpoint written by one process
loads into four gloo ranks (DDP, FSDP2) and the reverse, and the loaded model computes
bitwise what the saved one did; the torch.save file older checkpoints hold still
loads into a plain model, and a sharded model refuses it with a clear error.
"""

import os
import traceback

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

import checkpoint_fixtures as fx
from src.core.checkpointing import load_checkpoint_from_file
from src.core.memory_parallel import MemoryParallelController
from src.core.model import parameter_groups


def load_config(folder):
    return OmegaConf.create(
        {
            "type": "nano",
            "path": folder,
            "model_checkpoint_filename": fx.SAVE["model_checkpoint_filename"],
            "training_state_filename": fx.SAVE["training_state_filename"],
            "only_weights": False,
        }
    )


def fresh(config, mp_size, kind=None, world_size=1):
    """A model in the given layout, with optimizers in main.py's shape, untrained."""
    model = fx.build(config, seed=1)  # other weights than the saved run's
    banks = MemoryParallelController(model, mp_size, compute_dtype=torch.float32)
    ignored = banks.ignored_parameters()
    if kind == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        names = [n for n, p in model.named_parameters() if p in ignored]
        DDP._set_params_and_buffers_to_ignore_for_model(model, names)
        model = DDP(model)
    elif kind == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (world_size,))
        for block in model.encoder.blocks:
            fully_shard(block, mesh=mesh, ignored_params=ignored)
        fully_shard(model, mesh=mesh, ignored_params=ignored)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, 0.1, exclude=ignored, lr=fx.LR, bank_lr_ratio=1.0),
        lr=fx.LR,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    banks.build_optimizer(lr=fx.LR, weight_decay=0.0)
    return model, banks, optimizer, scheduler


def load_worker(rank, world_size, port, folder, config, kind, mp_size, out):
    try:
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
            LOCAL_RANK=str(rank),
        )
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        model, banks, optimizer, scheduler = fresh(config, mp_size, kind, world_size)
        load_checkpoint_from_file(load_config(folder), model, optimizer, scheduler)
        model.eval()
        with torch.no_grad():
            logits = model(fx.probe_ids())
        dist.barrier()
        if rank == 0:
            torch.save({"status": "ok", "logits": logits}, out)
    except Exception:  # noqa: BLE001
        if rank == 0 or not os.path.exists(out):
            torch.save({"status": "error", "message": traceback.format_exc()}, out)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def load_on_four_ranks(folder, config, kind, mp_size, out):
    from conftest import spawn_on_free_port

    spawn_on_free_port(
        load_worker,
        lambda port: (4, port, folder, config, kind, mp_size, out),
        4,
    )
    result = torch.load(out, weights_only=False)
    if result["status"] != "ok":
        pytest.fail(result["message"])
    return result["logits"]


def load_in_one_process(folder, config):
    os.environ["RANK"] = "0"
    model, banks, optimizer, scheduler = fresh(config, 1)
    load_checkpoint_from_file(load_config(folder), model, optimizer, scheduler)
    model.eval()
    with torch.no_grad():
        return model(fx.probe_ids())


@pytest.fixture(scope="module")
def one_process(tmp_path_factory):
    return fx.write_single_process(str(tmp_path_factory.mktemp("one")), legacy=False)


@pytest.fixture(scope="module")
def four_ranks(tmp_path_factory):
    return fx.write_multi_rank(
        str(tmp_path_factory.mktemp("four")), "fsdp2", 4, legacy=False
    )


def test_a_single_process_writes_dcp_and_no_torch_save_file(one_process):
    written = set(os.listdir(one_process["folder"]))
    assert {".metadata", "__0_0.distcp", "memory_parallel_slice0of1.pt"} <= written
    assert "__model_checkpoint_filename.pt" not in written


def test_a_single_process_checkpoint_loads_back(one_process):
    logits = load_in_one_process(one_process["folder"], one_process["config"])
    assert torch.equal(logits, one_process["logits"])


@pytest.mark.parametrize("kind, mp_size", [("ddp", 4), ("fsdp2", 2)])
def test_a_single_process_checkpoint_loads_on_four_ranks(
    one_process, tmp_path, kind, mp_size
):
    logits = load_on_four_ranks(
        one_process["folder"],
        one_process["config"],
        kind,
        mp_size,
        str(tmp_path / "out.pt"),
    )
    assert torch.equal(logits, one_process["logits"])


def test_a_four_rank_fsdp2_checkpoint_loads_in_one_process(four_ranks):
    logits = load_in_one_process(four_ranks["folder"], four_ranks["config"])
    assert torch.equal(logits, four_ranks["logits"])


def test_a_legacy_single_file_checkpoint_still_loads(tmp_path):
    legacy = fx.write_single_process(str(tmp_path / "legacy"), legacy=True)
    assert "__model_checkpoint_filename.pt" in os.listdir(legacy["folder"])
    logits = load_in_one_process(legacy["folder"], legacy["config"])
    assert torch.equal(logits, legacy["logits"])


def test_a_sharded_model_refuses_a_single_file_checkpoint(tmp_path):
    legacy = fx.write_single_process(str(tmp_path / "legacy"), legacy=True)
    out = str(tmp_path / "out.pt")
    from conftest import spawn_on_free_port

    with pytest.raises(Exception):
        spawn_on_free_port(
            load_worker,
            lambda port: (4, port, legacy["folder"], legacy["config"], "fsdp2", 4, out),
            4,
        )
    assert (
        "single-file (torch.save) checkpoint"
        in torch.load(out, weights_only=False)["message"]
    )


def test_a_checkpoint_of_another_model_is_still_refused(tmp_path):
    """The load is non-strict only about the banks. A checkpoint missing what the
    model needs is refused (by DCP itself); one holding tensors the model lacks --
    which DCP, reading only what it is asked for, would silently drop -- is refused
    by load_checkpoint_from_file."""
    os.environ["RANK"] = "0"
    dense = fx.write_single_process(
        str(tmp_path / "dense"), attention="gqa", mem_parallel=False, legacy=False
    )
    model, banks, optimizer, scheduler = fresh(fx.h4_config("ame"), 1)
    with pytest.raises(Exception, match="Missing key|does not have"):
        load_checkpoint_from_file(
            load_config(dense["folder"]), model, optimizer, scheduler
        )

    normed = fx.h4_config("gqa", overrides=["+common.attention.qk_norm=true"])
    plain = fx.h4_config("gqa")
    model = fx.build(normed)
    assert set(model.state_dict()) > set(fx.build(plain).state_dict())
    optimizer, scheduler = fx.train_steps(model, None, fx.batches())
    folder = fx.save_like_trainer(
        model, optimizer, scheduler, None, str(tmp_path / "normed"), 2, config=normed
    )
    smaller = fx.build(plain, seed=1)
    optimizer = torch.optim.AdamW(smaller.parameters(), lr=fx.LR)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    with pytest.raises(ValueError, match="does not have"):
        load_checkpoint_from_file(load_config(folder), smaller, optimizer, scheduler)
