"""The holdout check (src/core/holdout.py, scripts/eval_holdout.py), end to end.

documents/notes/ame_inference_plan.md, P0 step 4: a real main.py run on the CPU, its
checkpoint converted, and the export's replayed final_ce equal to the one the run
logged. Slow (a main.py run), and skipped without the local dummy dataset, like
tests/test_training_smoke.py.
"""

import json
import os
import re
import subprocess
import sys

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.core import export as ex
from src.core.holdout import holdout_ce

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (
            os.path.isdir(os.path.join(REPO_ROOT, "data"))
            and os.path.isdir(os.path.join(REPO_ROOT, "data_eval"))
        ),
        reason="local dummy dataset not present (data/ and data_eval/ are gitignored)",
    ),
]

N_STEPS = 12


def run_main(save_path, overrides):
    from conftest import free_port

    environment = {
        **os.environ,
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(free_port()),
    }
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
            *overrides,
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=900,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-4000:]
    return output


def composed(overrides):
    with initialize_config_dir(
        version_base=None, config_dir=os.path.join(REPO_ROOT, "configs")
    ):
        cfg = compose(config_name="tiny_local", overrides=list(overrides))
    return OmegaConf.to_container(cfg, resolve=True)


@pytest.mark.parametrize(
    "model_overrides",
    [
        ("common.attention.type=ame", "+trainer.mem_parallel_size=1"),
        ("common.attention.type=gqa",),
        # The attention gates (src/core/attention_gates.py), whose readout runs in
        # the eval forwards: AME recipe v5's read gate, and the dense option.
        (
            "common.attention.type=ame",
            "+trainer.mem_parallel_size=1",
            "++common.attention.ame={read_gate: elementwise, gate_activation: sigmoid}",
        ),
        (
            "common.attention.type=gqa",
            "++common.attention.gqa={read_gate: elementwise, gate_activation: sigmoid}",
        ),
    ],
    ids=["ame_mp1", "dense", "ame_mp1_v5_gate", "dense_gate"],
)
def test_a_converted_run_reproduces_its_logged_final_ce(tmp_path, model_overrides):
    save_path = str(tmp_path / "checkpoint")
    overrides = [
        "infrastructure.metric_logger.type=stdout",
        f"trainer.n_steps={N_STEPS}",
        f"trainer.checkpoint.save.path={save_path}",
        *model_overrides,
    ]
    output = run_main(save_path, overrides)
    match = re.search(r"final_ce over (\d+) samples: ([0-9.eE+-]+)", output)
    assert match, output[-3000:]
    logged = float(match.group(2))

    folder = ex.convert_checkpoint(
        os.path.join(save_path, f"step_{N_STEPS - 1}"),
        composed(overrides),
        out=str(tmp_path / "export"),
        final_ce=logged,
        cuda=False,
    )
    loaded = ex.load_export(folder)
    record = holdout_ce(loaded, eval_path=os.path.join(REPO_ROOT, "data_eval"))
    assert record["samples"] == int(match.group(1))
    assert abs(record["final_ce_as_logged"] - logged) < 1e-6, (record, logged)
    assert abs(record["holdout_ce"] - logged) < 1e-4, (record, logged)


def test_the_cli_prints_the_record(tmp_path, capsys):
    """scripts/eval_holdout.py on a converted export: the JSON names the gap."""
    import importlib.util

    save_path = str(tmp_path / "checkpoint")
    overrides = [
        "infrastructure.metric_logger.type=stdout",
        f"trainer.n_steps={N_STEPS}",
        f"trainer.checkpoint.save.path={save_path}",
    ]
    output = run_main(save_path, overrides)
    logged = float(
        re.search(r"final_ce over \d+ samples: ([0-9.eE+-]+)", output).group(1)
    )
    folder = ex.convert_checkpoint(
        os.path.join(save_path, f"step_{N_STEPS - 1}"),
        composed(overrides),
        out=str(tmp_path / "export"),
        final_ce=logged,
        cuda=False,
    )
    spec = importlib.util.spec_from_file_location(
        "eval_holdout_cli", os.path.join(REPO_ROOT, "scripts", "eval_holdout.py")
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    out = tmp_path / "record.json"
    cli.main(
        [
            "--export",
            folder,
            "--device",
            "cpu",
            "--eval-path",
            os.path.join(REPO_ROOT, "data_eval"),
            "--out",
            str(out),
        ]
    )
    record = json.loads(out.read_text())
    assert abs(record["gap"]) < 1e-6
    assert json.loads(capsys.readouterr().out) == record
