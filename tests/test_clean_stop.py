"""R5: stopping cleanly and continuing.

documents/notes/ame_inference_plan.md, P0 step 12: a run stops at the next step
boundary on SIGUSR1 or when its time limit nears, saves a resume checkpoint and
exits 0; exp.job requeues itself only when asked; scripts/resume_run.py resubmits a
run's job and refuses when one is still alive; RUNNING*.json keeps one job per run.
"""

import json
import os
import signal
import stat
import subprocess
import sys
import time

import pytest
from omegaconf import OmegaConf

import resolver  # noqa: F401  (registers the repo's OmegaConf resolvers)
from src.core import checkpointing as ck

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_DATA = os.path.isdir(os.path.join(REPO_ROOT, "data")) and os.path.isdir(
    os.path.join(REPO_ROOT, "data_eval")
)
slow_main = [
    pytest.mark.slow,
    pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present"),
]

RUN = [
    "common.attention.type=ame",
    "+trainer.mem_parallel_size=1",
    "trainer.checkpoint.resume=auto",
]


@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
def test_sigusr1_stops_at_the_next_step_and_the_run_continues(tmp_path):
    from run_helpers import main_py, scratch_dir

    workdir = scratch_dir(tmp_path)
    save = str(tmp_path / "checkpoint")
    overrides = [*RUN, "trainer.n_steps=40", f"trainer.checkpoint.save.path={save}"]
    code, output = main_py(
        overrides, stop_after=r"step:5 ", sig=signal.SIGUSR1, cwd=workdir
    )
    assert code == 0, output[-3000:]
    stopped = [
        line for line in output.splitlines() if "Stopped for continuation" in line
    ]
    assert len(stopped) == 1 and "(SIGUSR1)" in stopped[0], stopped
    step = int(stopped[0].split("after step ")[1].split()[0])
    assert 5 <= step < 39
    assert [s for s, _, _ in ck.complete_checkpoints(save)] == [step]
    assert "final_ce" not in output  # a stop is not the end of the run
    assert not os.path.exists(ck.running_marker_path(save))

    _, rest = main_py(overrides, cwd=workdir)
    assert f"step_{step}" in rest and "Continuing from" in rest
    assert sorted(os.listdir(save)) == ["step_39"]


@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
def test_the_time_limit_stops_the_run_and_leaves_word_to_requeue(tmp_path):
    from run_helpers import main_py, scratch_dir

    workdir = scratch_dir(tmp_path)
    save = str(tmp_path / "checkpoint")
    env = {"SLURM_JOB_END_TIME": str(time.time() + 25), "SLURM_JOB_ID": "777"}
    code, output = main_py(
        [
            *RUN,
            "trainer.n_steps=100000",
            f"trainer.checkpoint.save.path={save}",
            "trainer.checkpoint.stop_margin_min=0",
            "trainer.checkpoint.requeue=true",
        ],
        env=env,
        cwd=workdir,
    )
    assert code == 0
    assert "(time limit)" in output
    assert len(ck.complete_checkpoints(save)) == 1
    assert os.path.exists(os.path.join(workdir, "REQUEUE_777"))


@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="local dummy dataset not present")
def test_a_job_stop_file_stops_the_run_and_is_removed(tmp_path):
    from run_helpers import main_py, scratch_dir

    workdir = scratch_dir(tmp_path)
    save = str(tmp_path / "checkpoint")
    open(os.path.join(workdir, "STOP_888"), "w").close()
    code, output = main_py(
        [*RUN, "trainer.n_steps=40", f"trainer.checkpoint.save.path={save}"],
        env={"SLURM_JOB_ID": "888"},
        cwd=workdir,
    )
    assert code == 0 and "(STOP_888)" in output
    assert not os.path.exists(os.path.join(workdir, "STOP_888"))
    assert not os.path.exists(os.path.join(workdir, "REQUEUE_888"))  # requeue is off


# ---- exp.job -----------------------------------------------------------------


def generated(tmp_path, monkeypatch, requeue):
    from grid_generator.sbatch_builder import generate_sbatch_script

    monkeypatch.chdir(tmp_path)
    generate_sbatch_script(
        OmegaConf.create({"time": "0-01:00:00", "nodes": 1}),
        "generated_configs",
        2,
        None,
        None,
        requeue=requeue,
    )
    return (tmp_path / "exp.job").read_text()


def test_exp_job_requeues_only_when_asked(tmp_path, monkeypatch):
    plain = generated(tmp_path, monkeypatch, requeue=False)
    assert "scontrol requeue" not in plain and "trap" not in plain
    assert "--requeue" not in plain and "--open-mode" not in plain

    wrapped = generated(tmp_path, monkeypatch, requeue=True)
    assert "#SBATCH --requeue" in wrapped
    assert "#SBATCH --open-mode=append" in wrapped  # the first segment's log stays
    assert "trap 'touch \"STOP_${SLURM_JOB_ID}\"' USR1" in wrapped
    assert '    scontrol requeue "${SLURM_JOB_ID}"' in wrapped
    assert "+checkpoint_config.slurm_array_task_id=${SLURM_ARRAY_TASK_ID} &" in wrapped
    assert subprocess.run(["bash", "-n", str(tmp_path / "exp.job")]).returncode == 0


# ---- scripts/resume_run.py -------------------------------------------------------


def fake_cluster(tmp_path, squeue_lines):
    """squeue and sbatch stand-ins on PATH; sbatch records its arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text(
        "#!/bin/sh\ncat <<'EOF'\n" + "\n".join(squeue_lines) + "\nEOF\n"
    )
    (bin_dir / "sbatch").write_text(
        f'#!/bin/sh\necho "$PWD $@" > {tmp_path}/sbatch_args\necho "Submitted batch job 999"\n'
    )
    for name in ("squeue", "sbatch"):
        path = bin_dir / name
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(bin_dir)


def experiment(tmp_path, resume="auto"):
    exp = tmp_path / "llmrandom_cemetery" / "run_2026-11-27"
    (exp / "generated_configs").mkdir(parents=True)
    (exp / "exp.job").write_text(
        "#!/bin/bash -l\n#SBATCH --array=0-1\n"
        "srun torchrun main.py --config-path=generated_configs \\\n"
        "  --config-name=config_${SLURM_ARRAY_TASK_ID}.yaml\n"
    )
    for task in (0, 1):
        checkpoint = {"resume": resume} if resume else {}
        (exp / "generated_configs" / f"config_{task}.yaml").write_text(
            json.dumps({"trainer": {"checkpoint": checkpoint}})
        )
    return str(exp)


def resume_run(tmp_path, args, squeue_lines=()):
    bin_dir = fake_cluster(tmp_path, squeue_lines)
    env = {
        **os.environ,
        "PATH": bin_dir + os.pathsep + os.environ["PATH"],
        "USER": "me",
    }
    return subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "scripts", "resume_run.py"), *args],
        capture_output=True,
        text=True,
        env=env,
    )


def test_resume_run_resubmits_the_task_in_its_experiment_dir(tmp_path):
    exp = experiment(tmp_path)
    result = resume_run(
        tmp_path, [exp, "--task", "1"], [f"555|0|{exp}|RUNNING"]  # task 0 runs on
    )
    assert result.returncode == 0, result.stderr
    assert "Submitted batch job 999" in result.stdout
    assert (tmp_path / "sbatch_args").read_text().split() == [
        exp,
        "--array=1",
        "exp.job",
    ]


def test_resume_run_refuses_while_a_job_of_the_run_is_alive(tmp_path):
    exp = experiment(tmp_path)
    result = resume_run(tmp_path, [exp, "--task", "1"], [f"556|1|{exp}|PENDING"])
    assert result.returncode != 0 and "556 (PENDING)" in result.stderr
    assert not (tmp_path / "sbatch_args").exists()


def test_resume_run_refuses_a_run_that_would_start_over(tmp_path):
    exp = experiment(tmp_path, resume=None)
    result = resume_run(tmp_path, [exp, "--task", "0"])
    assert result.returncode != 0 and "start the run over" in result.stderr


def test_resume_run_needs_the_task_of_a_grid(tmp_path):
    result = resume_run(tmp_path, [experiment(tmp_path)])
    assert result.returncode != 0 and "pass --task" in result.stderr


# ---- RUNNING*.json ---------------------------------------------------------------


def test_one_job_per_run(tmp_path, monkeypatch):
    save = str(tmp_path / "checkpoint")
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    path = ck.claim_run(save)
    assert os.path.basename(path) == "RUNNING_task0.json"
    assert json.load(open(path))["job_id"] == "100"

    monkeypatch.setenv("SLURM_JOB_ID", "200")  # a second job on the same run
    monkeypatch.setattr(ck, "job_alive", lambda job: True)
    with pytest.raises(RuntimeError, match="job 100 is already working"):
        ck.claim_run(save)
    monkeypatch.setattr(ck, "job_alive", lambda job: False)  # 100 is gone
    assert json.load(open(ck.claim_run(save)))["job_id"] == "200"

    ck.release_run(path)
    assert not os.path.exists(path)


def test_a_requeued_job_takes_its_own_marker_over(tmp_path, monkeypatch):
    save = str(tmp_path / "checkpoint")
    monkeypatch.setenv("SLURM_JOB_ID", "300")
    path = ck.claim_run(save)
    record = json.load(open(path))
    record["pid"] = 1  # the same job id, before its requeue
    json.dump(record, open(path, "w"))
    monkeypatch.setattr(ck, "job_alive", lambda job: True)
    assert json.load(open(ck.claim_run(save)))["pid"] == os.getpid()


def test_release_leaves_another_process_marker(tmp_path):
    path = ck.claim_run(str(tmp_path / "checkpoint"))
    record = json.load(open(path))
    record["pid"] = record["pid"] + 1
    json.dump(record, open(path, "w"))
    ck.release_run(path)
    assert os.path.exists(path)


def test_requeue_without_resume_is_refused(tmp_path):
    from hydra import compose, initialize_config_dir

    from src.definitions import validate

    with initialize_config_dir(
        version_base=None, config_dir=os.path.join(REPO_ROOT, "configs")
    ):
        cfg = compose(
            config_name="tiny_local",
            overrides=[
                "trainer.checkpoint.requeue=true",
                f"trainer.checkpoint.save.path={tmp_path}",
            ],
        )
    with pytest.raises(ValueError, match="requeue needs"):
        validate(cfg)
