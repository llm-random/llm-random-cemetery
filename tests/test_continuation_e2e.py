"""Continuation, end to end -- the main test of format 2.

documents/notes/ame_inference_plan.md, P0 step 13. An uninterrupted run A, and a run
B killed (SIGKILL, as a node failure would) right after a mid-run checkpoint and
continued by a new process with `resume: auto`. B must end where A does: the same
loss at every step, the same final weights (backbone and AME banks), the same token
counts, and in the long single-process case the same `100/train/loss`.

Bitwise, in fp32 on the CPU, for one process and for 4 gloo ranks in the layout the
standard 4-GPU configs use (FSDP2, banks at mem_parallel_size 4). With DDP the
continuation is correct but not bitwise: DDP buckets gradients by parameter order
in its first iteration and rebuilds the buckets by gradient-ready order after it, so
the first step of a restarted job reduces in another order than the uninterrupted
run's same step -- one ulp, which then grows. Two uninterrupted DDP runs are bitwise
identical; FSDP2 has no such rebuild. The DDP case is held to a tolerance.

Also: a checkpoint write the kill interrupted (a `.tmp` folder) is never continued
from and is cleared; and continuing a run that had finished trains and writes
nothing.
"""

import os

import pytest
import torch

from src.core import checkpointing as ck
from src.core.export import _read_dcp_model

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (
            os.path.isdir(os.path.join(REPO_ROOT, "data"))
            and os.path.isdir(os.path.join(REPO_ROOT, "data_eval"))
        ),
        reason="local dummy dataset not present",
    ),
]

COMMON = [
    "trainer.checkpoint.resume=auto",
    "trainer.count_token_updates=true",
    "common.attention.type=ame",
]
FOUR_RANKS = ["+trainer.mem_parallel_size=4", "common.batch_size=8"]
# AME recipe v5's read gate (src/core/attention_gates.py), as configs/standard has it.
V5_GATE = "++common.attention.ame={read_gate: elementwise, gate_activation: sigmoid}"
# GDN-2 (src/core/gdn2.py) in place of COMMON's ame: the last value of a key wins.
GDN2 = "common.attention.type=gdn2"
GDN2_AND_AME = [GDN2, "++common.attention.mix={type: ame, layers: every_4th}", V5_GATE]
CASES = {
    # name: (ranks, layout overrides, n_steps, kill after, bitwise)
    # 130 steps: the 100-step average's window spans the continuation.
    "one_process": (1, ["+trainer.mem_parallel_size=1"], 130, 60, True),
    "four_ranks_fsdp2": (4, FOUR_RANKS, 60, 30, True),
    # The standard layouts with v5's gate on: its weights are backbone weights, so
    # the continuation restores them, and their AdamW state, like any other.
    "one_process_v5_gate": (1, ["+trainer.mem_parallel_size=1", V5_GATE], 40, 18, True),
    "four_ranks_fsdp2_v5_gate": (4, [*FOUR_RANKS, V5_GATE], 60, 30, True),
    # configs/gdn2: the pure stack, which has no banks, and the hybrid whose one AME
    # layer of four has them. Few steps, because the CPU runs the slow reference loop.
    "one_process_gdn2": (1, [GDN2], 24, 9, True),
    "four_ranks_fsdp2_gdn2": (4, [GDN2, "common.batch_size=8"], 24, 9, True),
    "four_ranks_fsdp2_gdn2_ame31": (4, [*FOUR_RANKS, *GDN2_AND_AME], 24, 9, True),
    "four_ranks_ddp": (
        4,
        [
            *FOUR_RANKS,
            "trainer.distributed.fsdp2=null",
            "trainer.distributed.ddp={bucket_cap_mb: 25}",
        ],
        60,
        30,
        False,
    ),
}
WITHOUT_BANKS = {"one_process_gdn2", "four_ranks_fsdp2_gdn2"}


def final_state(save, last):
    """The final checkpoint's model tensors, bank masters and token counts."""
    [(step, folder, meta)] = [c for c in ck.complete_checkpoints(save) if c[2]["final"]]
    assert step == last
    banks = {}
    for name in sorted(os.listdir(folder)):
        if name.startswith("memory_parallel_slice"):
            state = torch.load(os.path.join(folder, name), weights_only=False)
            for key, entry in state["banks"].items():
                banks[(key, entry["column_offset"])] = entry["master"]
    counts = torch.load(os.path.join(folder, "token_counts.pt"), weights_only=False)
    return _read_dcp_model(folder), banks, counts


@pytest.mark.parametrize("case", list(CASES))
def test_a_killed_and_continued_run_ends_where_the_uninterrupted_one_does(
    tmp_path, case
):
    from run_helpers import losses_by_step, main_py, scratch_dir

    ranks, layout, n_steps, kill_after, bitwise = CASES[case]
    last = n_steps - 1
    workdir = scratch_dir(tmp_path)
    overrides = [
        *COMMON,
        *layout,
        f"trainer.n_steps={n_steps}",
        f"trainer.checkpoint.save.interval={kill_after // 3}",
    ]
    a, b = str(tmp_path / "a"), str(tmp_path / "b")

    _, straight = main_py(
        [*overrides, f"trainer.checkpoint.save.path={a}"], cwd=workdir, ranks=ranks
    )
    _, first = main_py(
        [*overrides, f"trainer.checkpoint.save.path={b}"],
        stop_after=rf"Checkpoint complete: .*step_{kill_after}\b",
        cwd=workdir,
        ranks=ranks,
    )
    # A later save the kill interrupted: never continued from, cleared by the
    # continuation's next save.
    interrupted = os.path.join(b, f"step_{kill_after + kill_after // 3}.tmp")
    os.makedirs(interrupted)
    open(os.path.join(interrupted, "__0_0.distcp"), "wb").close()

    _, rest = main_py(
        [*overrides, f"trainer.checkpoint.save.path={b}"], cwd=workdir, ranks=ranks
    )
    assert f"Continuing from {os.path.join(b, f'step_{kill_after}')}" in rest
    assert not os.path.exists(interrupted)

    straight_losses = losses_by_step(straight)
    continued = {
        **{s: v for s, v in losses_by_step(first).items() if s <= kill_after},
        **losses_by_step(rest),
    }
    assert sorted(straight_losses) == list(range(n_steps))
    assert min(losses_by_step(rest)) == kill_after + 1
    tolerance = 0.0 if bitwise else 1e-4
    mismatched = {
        s: (straight_losses[s], continued.get(s))
        for s in straight_losses
        if abs(float(continued.get(s, "nan")) - float(straight_losses[s])) > tolerance
        or s not in continued
    }
    assert not mismatched, mismatched
    if n_steps > 100:
        assert losses_by_step(rest, "100/train/loss") == losses_by_step(
            straight, "100/train/loss"
        )

    model_a, banks_a, counts_a = final_state(a, last)
    model_b, banks_b, counts_b = final_state(b, last)
    assert model_a.keys() == model_b.keys()
    assert banks_a.keys() == banks_b.keys()
    assert bool(banks_a) == (case not in WITHOUT_BANKS)
    if bitwise:
        assert all(torch.equal(model_a[k], model_b[k]) for k in model_a)
        assert all(torch.equal(banks_a[k], banks_b[k]) for k in banks_a)
    # The data path is exact either way: the same tokens, counted alike.
    for key in ("occurrences", "steps_seen"):
        assert torch.equal(counts_a[key], counts_b[key]), key
    assert counts_b["steps"] == counts_a["steps"] == n_steps
    assert counts_b["first_step"] == 0

    # Continuing a run that had finished: nothing trained, nothing rewritten.
    final_meta = os.path.join(b, f"step_{last}", ck.META_FILE)
    before = os.path.getmtime(final_meta)
    _, again = main_py(
        [*overrides, f"trainer.checkpoint.save.path={b}"], cwd=workdir, ranks=ranks
    )
    assert "had already finished" in again
    assert losses_by_step(again) == {}
    assert os.path.getmtime(final_meta) == before
