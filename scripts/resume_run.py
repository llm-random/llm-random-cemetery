"""Resubmit a run's job to continue it from its newest checkpoint.

documents/notes/ame_inference_plan.md, R5. For a run that crashed, or stopped
without requeueing itself. It resubmits the experiment dir's own exp.job for one
array task -- the same code (the dir is the run's clone) and the same config -- and
the new job's `trainer.checkpoint.resume: auto` finds the newest complete
checkpoint across job ids.

    python scripts/resume_run.py <exp dir> [--task N] [--dry-run]

Refuses when the task's config does not continue (no trainer.checkpoint.resume),
or when a job of the same experiment dir and task is still pending or running:
two jobs would write the same checkpoints and W&B run.
"""

import argparse
import os
import re
import subprocess
import sys

import yaml

DEAD = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "NODE_FAIL",
    "PREEMPTED",
    "OUT_OF_MEMORY",
    "BOOT_FAIL",
    "DEADLINE",
}


def array_tasks(job_script):
    match = re.search(r"^#SBATCH --array=(\d+)-(\d+)", job_script, re.MULTILINE)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


def task_config(exp_dir, job_script, task):
    match = re.search(r"--config-path=(\S+)", job_script)
    if not match:
        raise SystemExit("exp.job names no --config-path")
    path = os.path.join(exp_dir, match.group(1), f"config_{task}.yaml")
    with open(path, encoding="utf-8") as f:
        return path, yaml.safe_load(f)


def alive_jobs(exp_dir, task):
    """Jobs of this user with this working directory and array task, not finished."""
    result = subprocess.run(
        ["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i|%K|%Z|%T"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    found = []
    for line in result.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 4:
            continue
        job, array_task, workdir, state = parts
        same_dir = os.path.realpath(workdir) == os.path.realpath(exp_dir)
        same_task = array_task in (str(task), "N/A")
        if same_dir and same_task and state not in DEAD:
            found.append(f"{job} ({state})")
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("exp_dir")
    parser.add_argument("--task", type=int, help="the array task (needed for grids)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    exp_dir = os.path.abspath(args.exp_dir)
    job_path = os.path.join(exp_dir, "exp.job")
    if not os.path.exists(job_path):
        raise SystemExit(f"no exp.job in {exp_dir}")
    with open(job_path, encoding="utf-8") as f:
        job_script = f.read()
    first, last = array_tasks(job_script)
    task = args.task
    if task is None:
        if first != last:
            raise SystemExit(f"exp.job is an array {first}-{last}: pass --task")
        task = first
    if not first <= task <= last:
        raise SystemExit(f"task {task} is not in the array {first}-{last}")

    config_path, config = task_config(exp_dir, job_script, task)
    checkpoint = (config.get("trainer") or {}).get("checkpoint") or {}
    if not checkpoint.get("resume"):
        raise SystemExit(
            f"{config_path} does not set trainer.checkpoint.resume, so a new job "
            "would start the run over instead of continuing it"
        )
    alive = alive_jobs(exp_dir, task)
    if alive:
        raise SystemExit(
            f"a job of this run is still pending or running: {', '.join(alive)}"
        )

    command = ["sbatch", f"--array={task}", "exp.job"]
    if args.dry_run:
        print(f"(cd {exp_dir} && {' '.join(command)})")
        return
    result = subprocess.run(command, cwd=exp_dir, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
