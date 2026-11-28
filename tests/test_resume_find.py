"""R2: finding a checkpoint to continue from, and the checks before using it.

documents/notes/ame_inference_plan.md, P0 step 10.
"""

import json
import os
import re

import pytest
from omegaconf import OmegaConf

from src.core import checkpointing as ck

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_DATA = os.path.isdir(os.path.join(REPO_ROOT, "data")) and os.path.isdir(
    os.path.join(REPO_ROOT, "data_eval")
)

CONFIG = {
    "common": {"h": 4},
    "trainer": {
        "n_steps": 12,
        "learning_rate": 0.001,
        "mem_parallel_size": 1,
        "distributed": None,
        "checkpoint": {"save": {"path": "checkpoint"}, "load": {"path": None}},
    },
    "infrastructure": {"metric_logger": {"new_wandb_job": False}},
}
LAYOUT = {"world_size": 1, "nnodes": 1, "distributed": None, "mem_parallel_size": 1}


def checkpoint(
    folder, step, layout=None, commit="abc", config=None, run_id="r1", files=None
):
    os.makedirs(folder, exist_ok=True)
    for name, size in (files or {}).items():
        with open(os.path.join(folder, name), "wb") as f:
            f.write(b"x" * size)
    with open(os.path.join(folder, ck.CONFIG_FILE), "w") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(config or CONFIG)))
    meta = {
        "format": ck.CHECKPOINT_FORMAT,
        "format_version": ck.CHECKPOINT_FORMAT_VERSION,
        "step": step,
        "final": False,
        "layout": layout or LAYOUT,
        "code_commit": commit,
        "wandb": {"run_id": run_id},
        "config_fingerprint": ck.config_fingerprint(config or CONFIG),
        "files": files or {},
    }
    with open(os.path.join(folder, ck.META_FILE), "w") as f:
        json.dump(meta, f)
    return folder


@pytest.fixture
def one_process(monkeypatch):
    for key in (
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "SLURM_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(ck.torch.cuda, "is_available", lambda: False)


def test_auto_takes_the_newest_complete_checkpoint_across_job_ids(
    tmp_path, monkeypatch, one_process
):
    root = str(tmp_path / "checkpoint")
    checkpoint(os.path.join(root, "100", "0", "step_4"), 4, files={"a": 2})
    checkpoint(os.path.join(root, "200", "0", "step_8"), 8, files={"a": 2})
    broken = checkpoint(os.path.join(root, "200", "0", "step_12"), 12, files={"a": 2})
    os.remove(os.path.join(broken, "a"))
    os.makedirs(os.path.join(root, "200", "0", "step_16.tmp"))
    checkpoint(os.path.join(root, "200", "1", "step_20"), 20)  # another task
    monkeypatch.setenv("SLURM_JOB_ID", "300")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    assert ck.find_resume_checkpoint(root, "auto") == os.path.join(
        root, "200", "0", "step_8"
    )


def test_auto_without_checkpoints_starts_fresh(tmp_path, one_process):
    assert ck.find_resume_checkpoint(str(tmp_path / "nothing"), "auto") is None
    assert ck.find_resume_checkpoint(str(tmp_path), None) is None


def test_an_explicit_folder_must_be_complete(tmp_path, one_process):
    good = checkpoint(str(tmp_path / "step_4"), 4, files={"a": 1})
    assert ck.find_resume_checkpoint(str(tmp_path), good) == good
    os.remove(os.path.join(good, "a"))
    with pytest.raises(ValueError, match="not a complete checkpoint"):
        ck.find_resume_checkpoint(str(tmp_path), good)


def test_a_matching_checkpoint_has_no_problems(tmp_path, one_process):
    folder = checkpoint(str(tmp_path / "step_4"), 4)
    assert ck.resume_problems(folder, CONFIG, "abc") == []


def test_another_layout_is_refused_unless_allowed(tmp_path, one_process):
    folder = checkpoint(str(tmp_path / "step_4"), 4, layout={**LAYOUT, "world_size": 4})
    [problem] = ck.resume_problems(folder, CONFIG, "abc")
    assert problem.startswith("layout:") and "'world_size': 4" in problem
    assert ck.resume_problems(folder, CONFIG, "abc", allow=["layout"]) == []


def test_another_commit_is_refused_unless_allowed(tmp_path, one_process):
    folder = checkpoint(str(tmp_path / "step_4"), 4, commit="old")
    [problem] = ck.resume_problems(folder, CONFIG, "new")
    assert problem.startswith("code:") and "old" in problem and "new" in problem
    assert ck.resume_problems(folder, CONFIG, "new", allow=["code"]) == []


def test_config_differences_are_listed_and_allowed_only_by_name(tmp_path, one_process):
    folder = checkpoint(str(tmp_path / "step_4"), 4)
    changed = json.loads(json.dumps(CONFIG))
    changed["trainer"]["n_steps"] = 24
    changed["trainer"]["learning_rate"] = 0.002
    [problem] = ck.resume_problems(folder, changed, "abc")
    assert "trainer.learning_rate" in problem and "trainer.n_steps" in problem
    [problem] = ck.resume_problems(folder, changed, "abc", allow=["trainer.n_steps"])
    assert "trainer.learning_rate" in problem and "trainer.n_steps" not in problem
    assert ck.resume_problems(folder, changed, "abc", allow=["trainer"]) == []
    # What a continuation may change anyway: where it loads from, how it continues,
    # the infrastructure.
    moved = json.loads(json.dumps(CONFIG))
    moved["trainer"]["checkpoint"]["load"]["path"] = folder
    moved["trainer"]["checkpoint"]["resume"] = "auto"
    moved["infrastructure"]["slurm"] = {"time": "1-00:00:00"}
    assert ck.resume_problems(folder, moved, "abc") == []


def test_new_wandb_job_does_not_block_a_continuation(tmp_path, one_process):
    """new_wandb_job is set by the global default (configs/_misc/default.yaml) and
    is about starting from loaded weights; a continuation continues its W&B run
    regardless (src/core/metric_loggers.get_metric_logger), so it is no reason
    to refuse one."""
    folder = checkpoint(str(tmp_path / "step_4"), 4)
    fresh = json.loads(json.dumps(CONFIG))
    fresh["infrastructure"]["metric_logger"]["new_wandb_job"] = True
    assert ck.resume_problems(folder, fresh, "abc") == []


def test_the_layout_is_what_takes_effect(monkeypatch):
    config = {"trainer": {"distributed": {"fsdp2": {"x": 1}}, "mem_parallel_size": 4}}
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(ck.torch.cuda, "is_available", lambda: True)
    assert ck.current_layout(config) == {
        "world_size": 8,
        "nnodes": 2,
        "distributed": "fsdp2",
        "mem_parallel_size": 4,
    }
    monkeypatch.setattr(ck.torch.cuda, "is_available", lambda: False)
    assert ck.current_layout(config)["distributed"] is None


@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
def test_resume_auto_picks_a_killed_run_up(tmp_path):
    from run_helpers import main_py

    save_path = str(tmp_path / "checkpoint")
    overrides = [
        "trainer.n_steps=12",
        "trainer.checkpoint.save.interval=4",
        f"trainer.checkpoint.save.path={save_path}",
        "trainer.checkpoint.resume=auto",
        "common.attention.type=ame",
        "+trainer.mem_parallel_size=1",
    ]
    _, first = main_py(overrides, stop_after=r"Checkpoint complete: .*step_8\b")
    assert "starting fresh" in first
    _, second = main_py(overrides)
    assert re.search(r"Continuing from .*step_8", second)
    assert sorted(os.listdir(save_path)) == ["step_11"]
    meta = ck.read_checkpoint_meta(os.path.join(save_path, "step_11"))
    assert meta["final"] is True

    _, refused = main_py(
        [*overrides, "trainer.learning_rate=0.002", "trainer.n_steps=16"], check=False
    )
    assert re.search(r"cannot continue from .*step_11", refused)
    assert "trainer.learning_rate" in refused


def test_layout_admits_the_keys_that_describe_a_layout(tmp_path, one_process):
    folder = checkpoint(str(tmp_path / "step_4"), 4, layout={**LAYOUT, "world_size": 4})
    moved = json.loads(json.dumps(CONFIG))
    moved["trainer"]["mem_parallel_size"] = 4
    moved["trainer"]["distributed"] = {"ddp": {"bucket_cap_mb": 25}}
    moved["trainer"]["gradient_accumulation_steps"] = 8
    assert ck.resume_problems(folder, moved, "abc", allow=["layout"]) == []
    moved["common"]["h"] = 6  # not a layout key
    [problem] = ck.resume_problems(folder, moved, "abc", allow=["layout"])
    assert "common.h" in problem and "mem_parallel_size" not in problem
