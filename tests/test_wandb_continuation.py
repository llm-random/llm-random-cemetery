"""R3: how a continued job treats the run's W&B history.

documents/notes/ame_inference_plan.md, P0 step 11, with Maciej's decision of
2026-11-27: W&B rewind and fork are in private preview for the team, so a
continuation `keep`s the rows W&B holds (the redone steps keep the failed job's
values) and `rewind` waits behind a switch. The tests use a file-backed fake wandb
(tests/fake_wandb) that follows W&B's history rules; one network test repeats the
`keep` case against the real service, on a scratch run.
"""

import json
import os
import sys

import pytest
from omegaconf import OmegaConf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(REPO_ROOT, "tests", "fake_wandb")
HAS_DATA = os.path.isdir(os.path.join(REPO_ROOT, "data")) and os.path.isdir(
    os.path.join(REPO_ROOT, "data_eval")
)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """The fake wandb, in place of the real one inside src.core.metric_loggers."""
    import importlib.util

    monkeypatch.setenv("FAKE_WANDB_DIR", str(tmp_path / "wandb"))
    spec = importlib.util.spec_from_file_location(
        "fake_wandb", os.path.join(FAKE, "wandb", "__init__.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import src.core.metric_loggers as ml

    monkeypatch.setattr(ml, "wandb", module)
    monkeypatch.setenv("RANK", "0")
    return module


def logger_config(new_wandb_job=False):
    return OmegaConf.create(
        {
            "type": "wandb",
            "wandb_entity": "ideas_cv",
            "project_name": "llm-random-test",
            "name": "r3",
            "tags": [],
            "new_wandb_job": new_wandb_job,
            "heavy_metrics_calculation_interval": 1,
        }
    )


def init_calls(fake):
    path = os.path.join(os.environ["FAKE_WANDB_DIR"], "init_calls.jsonl")
    return [json.loads(line) for line in open(path)]


def log_steps(logger, steps, value=lambda s: float(s)):
    for step in steps:
        logger.set_step(step)
        logger.log("train/loss", value(step))
        logger.flush()


def test_one_row_per_training_step(fake):
    from src.core.metric_loggers import get_metric_logger

    logger = get_metric_logger(logger_config())
    logger.set_step(0)
    logger.log("train/loss", 1.0)
    logger.flush()
    logger.log("eval/loss", 2.0)  # a second flush within the step
    logger.flush()
    logger.commit()
    log_steps(logger, [1, 2])
    logger.run.finish()
    rows = fake.history(logger.run.id)
    assert sorted(rows) == [0, 1, 2]
    assert rows[0]["steps/train/loss"] == 1.0 and rows[0]["steps/eval/loss"] == 2.0
    assert [rows[s]["step"] for s in rows] == [0, 1, 2]
    [call] = init_calls(fake)
    assert call["id"] is None and call["resume"] == "allow"
    assert len(logger.run.config["run_env_history"]) == 1


def written_run(fake, steps):
    from src.core.metric_loggers import get_metric_logger

    logger = get_metric_logger(logger_config())
    log_steps(logger, steps)
    logger.run.finish()
    return logger.run.id


def test_keep_reopens_the_run_and_skips_the_steps_it_holds(fake, caplog):
    import logging

    from src.core.metric_loggers import get_metric_logger

    run_id = written_run(fake, range(10))  # the failed job got to step 9
    logger = get_metric_logger(
        logger_config(), tracker_run_id=run_id, continue_from_step=6
    )
    assert logger.run.id == run_id and logger.skip_below == 10
    with caplog.at_level(logging.INFO, logger="src.core.metric_loggers"):
        log_steps(logger, range(7, 13), value=lambda s: 100.0 + s)
    # The redone steps are not sent, but their losses stay in the job's log.
    redone = [r.getMessage() for r in caplog.records if "Redone step" in r.getMessage()]
    assert redone == [f"Redone step {s}: train/loss {100.0 + s}" for s in (7, 8, 9)]
    logger.run.finish()
    rows = fake.history(run_id)
    assert sorted(rows) == list(range(13))
    assert [rows[s]["steps/train/loss"] for s in (7, 8, 9)] == [7.0, 8.0, 9.0]
    assert [rows[s]["steps/train/loss"] for s in (10, 11, 12)] == [110.0, 111.0, 112.0]
    assert init_calls(fake)[-1] == {
        "id": run_id,
        "resume": "allow",
        "resume_from": None,
        "name": "r3",
    }
    history = logger.run.config["run_env_history"]
    assert len(history) == 2 and history[-1]["continued_from_step"] == 6


def test_rewind_reopens_the_run_at_the_checkpoint(fake):
    from src.core.metric_loggers import get_metric_logger

    run_id = written_run(fake, range(10))
    logger = get_metric_logger(
        logger_config(),
        tracker_run_id=run_id,
        continue_from_step=6,
        continuation="rewind",
    )
    call = init_calls(fake)[-1]
    assert call["resume_from"] == f"{run_id}?_step=6" and call["resume"] is None
    log_steps(logger, range(7, 10), value=lambda s: 100.0 + s)
    logger.run.finish()
    rows = fake.history(run_id)
    assert [rows[s]["steps/train/loss"] for s in range(5, 10)] == [
        5.0,
        6.0,
        107.0,
        108.0,
        109.0,
    ]


def test_rewind_falls_back_to_the_last_written_row(fake):
    """The failed job died with its checkpoint's row still pending: rewind to the
    last row W&B has rather than to one it never got."""
    from src.core.metric_loggers import get_metric_logger

    run_id = written_run(fake, range(5))
    get_metric_logger(
        logger_config(),
        tracker_run_id=run_id,
        continue_from_step=6,
        continuation="rewind",
    )
    assert init_calls(fake)[-1]["resume_from"] == f"{run_id}?_step=4"


def test_new_wandb_job_does_not_split_a_continuation(fake):
    from src.core.metric_loggers import get_metric_logger

    run_id = written_run(fake, range(3))
    logger = get_metric_logger(
        logger_config(new_wandb_job=True), tracker_run_id=run_id, continue_from_step=2
    )
    assert logger.run.id == run_id
    fresh = get_metric_logger(logger_config(new_wandb_job=True), tracker_run_id=run_id)
    assert fresh.run.id != run_id  # a load that is not a continuation: a new run


def test_an_unknown_continuation_is_refused(fake):
    from src.core.metric_loggers import get_metric_logger

    with pytest.raises(ValueError, match="continuation"):
        get_metric_logger(logger_config(), continuation="overwrite")


def main_with_fake(tmp_path, overrides, **kwargs):
    from run_helpers import main_py

    env = {
        "FAKE_WANDB_DIR": str(tmp_path / "wandb"),
        "PYTHONPATH": os.pathsep.join([FAKE, os.environ.get("PYTHONPATH", "")]).rstrip(
            os.pathsep
        ),
    }
    return main_py(overrides, env=env, logger="wandb", **kwargs)


@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
@pytest.mark.parametrize("continuation", ["keep", "rewind"])
def test_a_continued_run_ends_with_the_uninterrupted_history(
    tmp_path, monkeypatch, continuation
):
    import importlib.util

    monkeypatch.setenv("FAKE_WANDB_DIR", str(tmp_path / "wandb"))
    # Read the runs the main.py subprocesses wrote with the fake's own helpers; the
    # subprocesses import it as `wandb` from tests/fake_wandb.
    spec = importlib.util.spec_from_file_location(
        "fake_wandb_reader", os.path.join(FAKE, "wandb", "__init__.py")
    )
    fake_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake_module)
    common = [
        "trainer.n_steps=12",
        "trainer.checkpoint.save.interval=4",
        "common.attention.type=ame",
        "+trainer.mem_parallel_size=1",
    ]
    main_with_fake(
        tmp_path, [*common, f"trainer.checkpoint.save.path={tmp_path / 'a'}"]
    )
    [straight] = fake_module.runs()

    continued = [
        *common,
        f"trainer.checkpoint.save.path={tmp_path / 'b'}",
        "trainer.checkpoint.resume=auto",
        f"trainer.checkpoint.wandb_continuation={continuation}",
    ]
    main_with_fake(tmp_path, continued, stop_after=r"Checkpoint complete: .*step_8\b")
    [run_id] = [r for r in fake_module.runs() if r != straight]
    main_with_fake(tmp_path, continued)
    assert sorted(fake_module.runs()) == sorted([straight, run_id])

    a, b = fake_module.history(straight), fake_module.history(run_id)
    assert sorted(b) == sorted(a)
    loss = "steps/train/loss"
    assert {s: b[s].get(loss) for s in b} == {s: a[s].get(loss) for s in a}
    calls = [c for c in init_calls(fake_module) if c["id"] == run_id]
    if continuation == "keep":
        assert calls == [
            {
                "id": run_id,
                "resume": "allow",
                "resume_from": None,
                "name": calls[0]["name"],
            }
        ]
    else:
        assert calls[0]["resume_from"] == f"{run_id}?_step=8"
    config = json.load(open(os.path.join(str(tmp_path / "wandb"), f"{run_id}.json")))[
        "config"
    ]
    assert len(config["run_env_history"]) == 2


@pytest.mark.network
@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
@pytest.mark.skipif(not os.environ.get("WANDB_API_KEY"), reason="no W&B key")
def test_keep_against_the_real_service(tmp_path):
    """The keep case end to end on W&B itself: scratch runs in the test project,
    one uninterrupted and one killed after step 8 and continued. The continued run
    is one run with one row per step and the uninterrupted run's losses."""
    import time

    import wandb

    from run_helpers import main_py

    common = [
        "trainer.n_steps=12",
        "trainer.checkpoint.save.interval=4",
        "common.attention.type=ame",
        "+trainer.mem_parallel_size=1",
        "infrastructure.metric_logger.project_name=llm-random-test",
        "infrastructure.metric_logger.tags=[ame_export,r3_probe]",
    ]
    _, straight_out = main_py(
        [
            *common,
            "infrastructure.metric_logger.name=ame_export_r3_straight",
            f"trainer.checkpoint.save.path={tmp_path / 'a'}",
        ],
        logger="wandb",
    )
    continued = [
        *common,
        "infrastructure.metric_logger.name=ame_export_r3_continued",
        f"trainer.checkpoint.save.path={tmp_path / 'b'}",
        "trainer.checkpoint.resume=auto",
    ]
    main_py(continued, logger="wandb", stop_after=r"Checkpoint complete: .*step_8\b")
    _, continued_out = main_py(continued, logger="wandb")

    import torch

    def run_id(folder):
        meta = json.load(open(os.path.join(folder, "step_11", "meta.json")))
        return meta["wandb"]["run_id"]

    api = wandb.Api()
    histories = {}
    for name, folder in (("a", tmp_path / "a"), ("b", tmp_path / "b")):
        rid = run_id(str(folder))
        for _ in range(30):
            run = api.run(f"ideas_cv/llm-random-test/{rid}")
            rows = list(run.scan_history(keys=["_step", "steps/train/loss"]))
            if len(rows) >= 12:
                break
            time.sleep(10)
        histories[name] = {r["_step"]: r["steps/train/loss"] for r in rows}
        histories[name + "_config"] = run.config
    assert sorted(histories["b"]) == list(range(12))
    assert histories["b"] == histories["a"]
    assert len(histories["b_config"]["run_env_history"]) == 2
