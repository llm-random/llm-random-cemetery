"""T2: named, layout-independent bank sidecars (v2).

documents/notes/ame_inference_plan.md, P0 step 7. The banks are saved at
mem_parallel_size 4 on four gloo ranks and loaded at 4, 2 and 1, and in a single
process: the masters and the AdamW moments come back exactly, and one more optimizer
step after the load equals the step an uninterrupted run takes. float64 and the toy
model of tests/test_memory_parallel.py, as its gates use.
"""

import os
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from src.core.memory_parallel import MemoryParallelController
from src.core.model import parameter_groups
from test_memory_parallel import (
    DMODEL,
    GA,
    GROUPED,
    LR,
    VOCAB,
    build_model,
    micro_batches,
)

SAVED_STEPS = 3


def make_optimizers(model, banks):
    optimizer = torch.optim.AdamW(
        parameter_groups(
            model, 0.1, exclude=banks.ignored_parameters(), lr=LR, bank_lr_ratio=1.0
        ),
        lr=LR,
    )
    banks.build_optimizer(lr=LR, weight_decay=0.0)
    return optimizer


def step_once(model, banks, optimizer, batches, step):
    banks.materialize()
    for i in range(GA):
        ids = batches[step * GA + i]
        logits = model(ids)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1)
        )
        (loss / GA).backward()
    banks.reduce()
    optimizer.step()
    optimizer.zero_grad()
    banks.step(lr=LR)
    banks.zero_grad()


def full_width(banks, tensors):
    """Per-bank tensors at full width: this rank's slices gathered in mp order."""
    out = []
    for tensor in tensors:
        if banks.mp_size == 1:
            out.append(tensor.detach().clone())
            continue
        slices = [torch.empty_like(tensor) for _ in range(banks.mp_size)]
        dist.all_gather(slices, tensor.contiguous(), group=banks.mp_group)
        out.append(torch.cat(slices, dim=1))
    return out


def bank_state(banks):
    """(masters, exp_avg, exp_avg_sq) at full width, in controller order."""
    moments = [banks.optimizer.state[bank.master] for bank in banks.banks]
    return (
        full_width(banks, [bank.master for bank in banks.banks]),
        full_width(banks, [m["exp_avg"] for m in moments]),
        full_width(banks, [m["exp_avg_sq"] for m in moments]),
    )


def worker(rank, world_size, port, phase, mp_size, folder, options=None):
    """`options`: build_model's, e.g. GROUPED."""
    out = os.path.join(folder, f"{phase}_mp{mp_size}_w{world_size}.pt")
    try:
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
            LOCAL_RANK=str(rank),
        )
        if world_size > 1:
            dist.init_process_group("gloo", rank=rank, world_size=world_size)
        model = build_model(**(options or {}))
        banks = MemoryParallelController(model, mp_size, compute_dtype=torch.float64)
        optimizer = make_optimizers(model, banks)
        batches = micro_batches(rank, n=GA * (SAVED_STEPS + 1))
        result = {"status": "ok"}
        if phase == "save":
            for step in range(SAVED_STEPS):
                step_once(model, banks, optimizer, batches, step)
            torch.save(
                {"model": model.state_dict(), "optim": optimizer.state_dict()},
                os.path.join(folder, f"backbone_rank{rank}.pt"),
            )
            banks.save(folder)
            result["saved"] = bank_state(banks)
            step_once(model, banks, optimizer, batches, SAVED_STEPS)
            result["next"] = full_width(banks, [b.master for b in banks.banks])
        else:
            if world_size > 1:
                backbone = torch.load(
                    os.path.join(folder, f"backbone_rank{rank}.pt"), weights_only=False
                )
                model.load_state_dict(backbone["model"])
                optimizer.load_state_dict(backbone["optim"])
            banks.load(folder)
            result["loaded"] = bank_state(banks)
            if world_size > 1:
                step_once(model, banks, optimizer, batches, SAVED_STEPS)
                result["next"] = full_width(banks, [b.master for b in banks.banks])
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            torch.save(result, out)
    except Exception:  # noqa: BLE001 -- reported through the file
        if rank == 0 or not os.path.exists(out):
            torch.save({"status": "error", "message": traceback.format_exc()}, out)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(phase, mp_size, folder, world_size=4, options=None):
    from conftest import spawn_on_free_port

    if world_size == 1:
        worker(0, 1, 0, phase, mp_size, folder, options)
    else:
        spawn_on_free_port(
            worker,
            lambda port: (world_size, port, phase, mp_size, folder, options),
            world_size,
        )
    result = torch.load(
        os.path.join(folder, f"{phase}_mp{mp_size}_w{world_size}.pt"),
        weights_only=False,
    )
    if result["status"] != "ok":
        pytest.fail(result["message"])
    return result


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("v2"))
    return folder, run("save", 4, folder)


def test_the_save_writes_one_named_file_per_slice(saved):
    folder, _ = saved
    files = sorted(n for n in os.listdir(folder) if n.startswith("memory_parallel"))
    assert files == [f"memory_parallel_slice{r}of4.pt" for r in range(4)]
    state = torch.load(os.path.join(folder, files[1]), weights_only=False)
    assert state["format_version"] == 2 and state["slice"] == 1
    entry = state["banks"]["blocks.0.attention.q_bank.weight"]
    assert entry["column_offset"] == entry["slice_width"] == entry["width"] // 4
    assert {"master", "exp_avg", "exp_avg_sq", "step"} <= set(entry)


@pytest.mark.parametrize("mp_size", [4, 2, 1])
def test_a_reload_at_another_mem_parallel_size_is_exact(saved, mp_size):
    folder, reference = saved
    loaded = run("load", mp_size, folder)
    for what, ref, got in zip(
        ("master", "exp_avg", "exp_avg_sq"), reference["saved"], loaded["loaded"]
    ):
        for i, (a, b) in enumerate(zip(ref, got)):
            assert torch.equal(a, b), f"{what} of bank {i} at mp={mp_size}"
    for i, (a, b) in enumerate(zip(reference["next"], loaded["next"])):
        assert torch.allclose(a, b, rtol=0, atol=1e-12), (
            f"bank {i}: the step after loading at mp={mp_size} is not the "
            "uninterrupted run's"
        )


def test_a_single_process_reads_the_four_rank_banks(saved):
    folder, reference = saved
    loaded = run("load", 1, folder, world_size=1)
    for ref, got in zip(reference["saved"], loaded["loaded"]):
        assert all(torch.equal(a, b) for a, b in zip(ref, got))


def test_grouped_banks_reload_at_another_layout(tmp_path):
    """Grouped keys and values (common.attention.ame.gqa): a K bank is half as wide as
    a Q bank, so each bank's columns are cut by its own width."""
    folder = str(tmp_path)
    reference = run("save", 4, folder, options=GROUPED)
    widths = [master.shape[1] for master in reference["saved"][0]]
    assert widths == [DMODEL, DMODEL // 2] * (len(widths) // 2)

    resharded = run("load", 2, folder, options=GROUPED)
    single = run("load", 1, folder, world_size=1, options=GROUPED)
    for loaded in (resharded, single):
        for ref, got in zip(reference["saved"], loaded["loaded"]):
            assert all(torch.equal(a, b) for a, b in zip(ref, got))
    for a, b in zip(reference["next"], resharded["next"]):
        assert torch.allclose(a, b, rtol=0, atol=1e-12)


def test_v1_sidecars_still_load_at_their_own_layout(tmp_path):
    torch.manual_seed(0)
    model = build_model()
    banks = MemoryParallelController(model, 1, compute_dtype=torch.float64)
    optimizer = make_optimizers(model, banks)
    step_once(model, banks, optimizer, micro_batches(0, n=GA), 0)
    torch.save(banks.state_dict(), tmp_path / banks.SIDECAR.format(rank=0))
    expected = [b.master.clone() for b in banks.banks]

    fresh = MemoryParallelController(
        build_model(seed=1), 1, compute_dtype=torch.float64
    )
    fresh.load(str(tmp_path), with_optimizer=False)
    assert all(torch.equal(a, b.master) for a, b in zip(expected, fresh.banks))
