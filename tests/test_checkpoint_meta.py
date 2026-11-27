"""T1: config.yaml and the meta.json manifest beside every checkpoint.

documents/notes/ame_inference_plan.md, P0 step 6.
"""

import json
import os
import re
import subprocess
import sys

import pytest
from omegaconf import OmegaConf

from src.core import checkpointing as ck

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = {
    "common": {"h": 4},
    "trainer": {
        "n_steps": 10,
        "learning_rate": 0.001,
        "checkpoint": {"load": {"path": "a"}, "resume": "auto", "save": {"path": "c"}},
    },
    "infrastructure": {"metric_logger": {"name": "x"}, "slurm": {"time": "1:00"}},
}


def changed(dotted, value):
    config = json.loads(json.dumps(CONFIG))
    node = config
    *path, last = dotted.split(".")
    for part in path:
        node = node.setdefault(part, {})
    node[last] = value
    return config


def test_the_fingerprint_ignores_what_a_continuation_may_change():
    base = ck.config_fingerprint(CONFIG)
    for dotted in (
        "trainer.checkpoint.load.path",
        "trainer.checkpoint.resume",
        "infrastructure.slurm.time",
        "infrastructure.metric_logger.name",
    ):
        assert ck.config_fingerprint(changed(dotted, "other")) == base, dotted
    for dotted in ("trainer.n_steps", "trainer.learning_rate", "common.h"):
        assert ck.config_fingerprint(changed(dotted, 7)) != base, dotted
    assert ck.config_fingerprint(None) is None


def test_the_differences_are_named():
    other = changed("trainer.learning_rate", 0.002)
    other = {**other, "common": {"h": 6, "extra": 1}}
    assert ck.config_differences(CONFIG, other) == [
        "common.extra",
        "common.h",
        "trainer.learning_rate",
    ]
    assert ck.config_differences(CONFIG, changed("infrastructure.slurm.time", 9)) == []


def test_the_manifest_lists_the_files_and_is_written_last(tmp_path):
    folder = tmp_path / "step_3"
    folder.mkdir()
    (folder / "a.bin").write_bytes(b"12345")
    record = ck.write_checkpoint_meta(str(folder), CONFIG, {"step": 3})
    assert record["files"] == {
        "a.bin": 5,
        "config.yaml": record["files"]["config.yaml"],
    }
    assert record["format"] == "nano-checkpoint" and record["format_version"] == 2
    assert record["config_fingerprint"] == ck.config_fingerprint(CONFIG)
    assert ck.read_checkpoint_meta(str(folder)) == record
    assert OmegaConf.to_container(OmegaConf.load(folder / "config.yaml")) == CONFIG
    assert not (folder / "meta.json.tmp").exists()
    assert ck.read_checkpoint_meta(str(tmp_path)) is None


@pytest.mark.slow
@pytest.mark.skipif(
    not (
        os.path.isdir(os.path.join(REPO_ROOT, "data"))
        and os.path.isdir(os.path.join(REPO_ROOT, "data_eval"))
    ),
    reason="local dummy dataset not present (data/ and data_eval/ are gitignored)",
)
def test_every_checkpoint_of_a_run_carries_its_config_and_manifest(tmp_path):
    from conftest import free_port

    save_path = str(tmp_path / "checkpoint")
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "main.py",
            "--config-path",
            "configs",
            "--config-name",
            "tiny_local",
            "infrastructure.metric_logger.type=stdout",
            "trainer.n_steps=12",
            "trainer.checkpoint.save.interval=5",
            f"trainer.checkpoint.save.path={save_path}",
            "common.attention.type=ame",
            "+trainer.mem_parallel_size=1",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(free_port())},
        capture_output=True,
        text=True,
        timeout=900,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-3000:]
    logged = float(
        re.search(r"final_ce over \d+ samples: ([0-9.eE+-]+)", output).group(1)
    )
    head = subprocess.run(
        ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    folders = sorted(os.listdir(save_path), key=lambda n: int(n.split("_")[1]))
    assert folders == ["step_5", "step_10", "step_11"]
    metas = [ck.read_checkpoint_meta(os.path.join(save_path, f)) for f in folders]
    for folder, meta in zip(folders, metas):
        listed = set(meta["files"])
        assert {"config.yaml", "__training_state_filename.pt"} <= listed, folder
        assert listed == set(os.listdir(os.path.join(save_path, folder))) - {
            "meta.json"
        }
        assert meta["step"] == int(folder.split("_")[1])
        assert meta["n_steps"] == 12
        assert meta["code_commit"] == head
        assert meta["layout"] == {
            "world_size": 1,
            "nnodes": 1,
            "distributed": None,
            "mem_parallel_size": 1,
        }
        assert meta["training_numerics"]["device"] == "cpu"
    assert [m["final"] for m in metas] == [False, False, True]
    assert metas[-1]["final_ce"] == logged and metas[0]["final_ce"] is None
    assert len({m["config_fingerprint"] for m in metas}) == 1
    config = OmegaConf.load(os.path.join(save_path, "step_11", "config.yaml"))
    assert config.trainer.n_steps == 12
    assert config.common.attention.type == "ame"
