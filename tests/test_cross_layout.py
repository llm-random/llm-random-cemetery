"""The cross-layout opt-in: `resume_allow: [layout]`.

documents/notes/ame_inference_plan.md, P0 step 14. A resume checkpoint is tied to
the GPU layout that wrote it: continuing elsewhere is refused unless resume_allow
names `layout`. With it, the model and optimizer come back through DCP and the v2
bank sidecars (which reshard) and the run continues correctly -- not bitwise, since
the reductions now run over another number of ranks, and each rank's random state
has no counterpart.

A 1-process checkpoint continued on 4 gloo ranks (DDP, banks at mem_parallel_size
4), and the reverse; each matches the uninterrupted 1-process run within float
tolerance. The data is the same at any GPU count (world_size_independent, as the
standard FineWeb runs read it).
"""

import os

import pytest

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

N_STEPS = 40
KILL_AFTER = 20
COMMON = [
    f"trainer.n_steps={N_STEPS}",
    "trainer.checkpoint.save.interval=10",
    "trainer.checkpoint.resume=auto",
    "common.attention.type=ame",
    "common.batch_size=8",
    "trainer.train_dataloader.dataset.world_size_independent=true",
]
LAYOUT = {
    1: ["+trainer.mem_parallel_size=1"],
    4: [
        "+trainer.mem_parallel_size=4",
        "trainer.distributed.fsdp2=null",
        "trainer.distributed.ddp={bucket_cap_mb: 25}",
    ],
}


def close(a, b, tolerance=1e-3):
    return {
        s: (a[s], b.get(s))
        for s in a
        if abs(float(a[s]) - float(b.get(s, "nan"))) > tolerance
    }


@pytest.mark.parametrize("before, after", [(1, 4), (4, 1)], ids=["1_to_4", "4_to_1"])
def test_a_run_continues_on_another_layout_when_allowed(tmp_path, before, after):
    from run_helpers import losses_by_step, main_py, scratch_dir

    workdir = scratch_dir(tmp_path)
    _, straight = main_py(
        [*COMMON, *LAYOUT[1], f"trainer.checkpoint.save.path={tmp_path / 'a'}"],
        cwd=workdir,
    )
    save = f"trainer.checkpoint.save.path={tmp_path / 'b'}"
    main_py(
        [*COMMON, *LAYOUT[before], save],
        stop_after=rf"Checkpoint complete: .*step_{KILL_AFTER}\b",
        cwd=workdir,
        ranks=before,
    )

    code, refused = main_py(
        [*COMMON, *LAYOUT[after], save], cwd=workdir, ranks=after, check=False
    )
    assert code != 0 and "layout: written at" in refused

    _, rest = main_py(
        [*COMMON, *LAYOUT[after], save, "trainer.checkpoint.resume_allow=[layout]"],
        cwd=workdir,
        ranks=after,
    )
    assert "Continuing from" in rest
    continued = losses_by_step(rest)
    assert min(continued) == KILL_AFTER + 1 and max(continued) == N_STEPS - 1
    straight_losses = {
        s: v for s, v in losses_by_step(straight).items() if s in continued
    }
    assert not close(straight_losses, continued)
