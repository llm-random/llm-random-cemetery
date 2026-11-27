"""R1: the resume checkpoint (format 2) as it is written.

documents/notes/ame_inference_plan.md, P0 step 9: what a checkpoint folder holds,
the .tmp -> rename protocol, keep_last rotation, the end-of-run cleanup, and that
deletion never touches another run's folders.
"""

import json
import os
import re

import pytest

from src.core import checkpointing as ck

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_DATA = os.path.isdir(os.path.join(REPO_ROOT, "data")) and os.path.isdir(
    os.path.join(REPO_ROOT, "data_eval")
)
needs_main = [
    pytest.mark.slow,
    pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present"),
]

FORMAT_2_FILES = {
    ".metadata",
    "__0_0.distcp",
    "memory_parallel_slice0of1.pt",
    "resume_state_rank0.pt",
    "trainer_state.pt",
    "__training_state_filename.pt",
    "token_counts.pt",
    "config.yaml",
    "meta.json",
}


def fake_checkpoint(
    folder, step, final=False, run_id=None, fingerprint="ours", files=None
):
    os.makedirs(folder, exist_ok=True)
    files = files or {}
    for name, size in files.items():
        with open(os.path.join(folder, name), "wb") as f:
            f.write(b"x" * size)
    meta = {
        "format": ck.CHECKPOINT_FORMAT,
        "format_version": ck.CHECKPOINT_FORMAT_VERSION,
        "step": step,
        "final": final,
        "wandb": {"run_id": run_id} if run_id else None,
        "config_fingerprint": fingerprint,
        "files": files,
    }
    with open(os.path.join(folder, ck.META_FILE), "w") as f:
        json.dump(meta, f)


def test_rotation_keeps_the_newest_of_this_run_only(tmp_path):
    root = str(tmp_path / "checkpoint")
    for step in (3, 6, 9):
        fake_checkpoint(os.path.join(root, f"step_{step}"), step, files={"a": 1})
    fake_checkpoint(os.path.join(root, "step_5"), 5, fingerprint="another run")
    fake_checkpoint(os.path.join(root, "step_11"), 11, final=True)
    os.makedirs(os.path.join(root, "step_12.tmp"))
    deleted = ck.rotate_checkpoints(root, 2, None, "ours")
    assert deleted == [os.path.join(root, "step_3")]
    assert sorted(os.listdir(root)) == [
        "step_11",
        "step_12.tmp",
        "step_5",
        "step_6",
        "step_9",
    ]
    ck.rotate_checkpoints(root, 0, None, "ours")
    assert sorted(os.listdir(root)) == ["step_11", "step_12.tmp", "step_5"]


def test_incomplete_and_temporary_folders_are_never_checkpoints(tmp_path):
    root = str(tmp_path / "checkpoint")
    fake_checkpoint(os.path.join(root, "step_3"), 3, files={"a": 4})
    fake_checkpoint(os.path.join(root, "step_6"), 6, files={"a": 4})
    os.remove(os.path.join(root, "step_6", "a"))  # a listed file is gone
    fake_checkpoint(os.path.join(root, "step_9"), 9, files={"a": 4})
    with open(os.path.join(root, "step_9", "a"), "wb") as f:
        f.write(b"x")  # a listed file is the wrong size
    os.makedirs(os.path.join(root, "step_12.tmp"))
    os.makedirs(os.path.join(root, "step_15"))  # no manifest at all
    assert [s for s, _, _ in ck.complete_checkpoints(root)] == [3]
    assert ck.remove_stale_temporaries(root) == [os.path.join(root, "step_12.tmp")]


def test_an_array_task_finds_its_checkpoints_across_job_ids(tmp_path, monkeypatch):
    root = str(tmp_path / "checkpoint")
    fake_checkpoint(os.path.join(root, "100", "0", "step_3"), 3)
    fake_checkpoint(os.path.join(root, "200", "0", "step_6"), 6)
    fake_checkpoint(os.path.join(root, "200", "1", "step_9"), 9)  # another task
    monkeypatch.setenv("SLURM_JOB_ID", "300")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    assert [s for s, _, _ in ck.complete_checkpoints(root)] == [3, 6]


@pytest.mark.parametrize("_", [0], ids=["main.py"])
@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
def test_a_finished_run_keeps_its_final_checkpoint_only(tmp_path, _):
    from run_helpers import main_py

    save_path = str(tmp_path / "checkpoint")
    stale = os.path.join(save_path, "step_99.tmp")
    os.makedirs(stale)
    other = os.path.join(save_path, "step_4")
    fake_checkpoint(other, 4, fingerprint="another run")
    main_py(
        [
            "trainer.n_steps=12",
            "trainer.checkpoint.save.interval=3",
            f"trainer.checkpoint.save.path={save_path}",
            "common.attention.type=ame",
            "+trainer.mem_parallel_size=1",
            "trainer.count_token_updates=true",
        ]
    )
    assert sorted(os.listdir(save_path)) == ["step_11", "step_4"]
    final = os.path.join(save_path, "step_11")
    assert set(os.listdir(final)) == FORMAT_2_FILES
    meta = ck.read_checkpoint_meta(final)
    assert meta["final"] is True and ck.is_complete(final, meta)
    assert set(meta["files"]) == FORMAT_2_FILES - {"meta.json"}
    assert ck.read_checkpoint_meta(other)["config_fingerprint"] == "another run"


@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
def test_a_killed_run_leaves_its_newest_checkpoints(tmp_path):
    from run_helpers import main_py

    save_path = str(tmp_path / "checkpoint")
    _, output = main_py(
        [
            "trainer.n_steps=40",
            "trainer.checkpoint.save.interval=3",
            f"trainer.checkpoint.save.path={save_path}",
            "trainer.checkpoint.save.keep_last=2",
            "common.attention.type=ame",
            "+trainer.mem_parallel_size=1",
        ],
        # After the rotation that follows step_18's completion, not right after the
        # completion itself: rotation runs once a newer checkpoint is complete.
        stop_after=r"Removed the periodic checkpoint .*step_12\b",
    )
    complete = [s for s, _, _ in ck.complete_checkpoints(save_path)]
    assert complete == [15, 18], (complete, os.listdir(save_path))
    for step in complete:
        folder = os.path.join(save_path, f"step_{step}")
        meta = ck.read_checkpoint_meta(folder)
        assert meta["final"] is False and meta["step"] == step
        assert {"config.yaml", "trainer_state.pt", "resume_state_rank0.pt"} <= set(
            os.listdir(folder)
        )
