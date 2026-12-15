import shlex
from typing import Any

from omegaconf import DictConfig


def create_slurm_parameters(slurm_config: DictConfig) -> list[str]:
    def _as_sbatch_flag(key: str, value: Any) -> str:
        key = key.replace("_", "-")
        if value is True:
            return f"#SBATCH --{key}"
        value = shlex.quote(str(value))
        return f"#SBATCH --{key}={value}"

    lines = []
    if slurm_config is not None:
        for param in sorted(slurm_config):
            lines.append(_as_sbatch_flag(param, slurm_config[param]))

    return lines


def create_master_node_configuration() -> list[str]:
    return [
        "",
        "export MASTER_ADDR=$(scontrol show hostname ${SLURM_NODELIST} | head -n 1)",
        'if [ -z "${SLURM_ARRAY_TASK_ID}" ]; then',
        "    export MASTER_PORT=$((40000 + ${SLURM_JOB_ID} % 10000))",
        "else",
        "    export MASTER_PORT=$((30000 + (${SLURM_JOB_ID} % 1250) * 8 + (${SLURM_ARRAY_TASK_ID} % 8)))",
        "fi",
    ]


def create_program_call(config_folder):
    return [
        "srun torchrun --nnodes=${SLURM_NNODES}\\",
        "  --nproc-per-node=${SLURM_GPUS_ON_NODE} \\",
        "  --rdzv-id=${SLURM_JOBID} \\",
        "  --rdzv-backend=c10d \\",
        "  --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} \\",
        "  main.py \\",
        f"    --config-path={config_folder} \\",
        "    --config-name=config_${SLURM_ARRAY_TASK_ID}.yaml \\",
        "    +checkpoint_config.slurm_array_task_id=${SLURM_ARRAY_TASK_ID}",
    ]


def wrap_for_requeue(program_call: list[str]) -> list[str]:
    """Run the program so a clean stop can requeue the job
    (documents/notes/ame_inference_plan.md, R5).

    srun runs in the background so the batch shell can take SIGUSR1 (sent with
    `scancel --batch --signal=USR1 <job>`, or by `--signal=B:USR1@<s>`) and turn it
    into STOP_<job id>, which the trainer checks every step; torchrun itself would
    die of a USR1. After a clean stop the trainer leaves REQUEUE_<job id>, and the
    job requeues itself: same job id, and `resume: auto` picks the run up.
    """
    call = list(program_call)
    call[-1] = call[-1] + " &"
    return [
        "trap 'touch \"STOP_${SLURM_JOB_ID}\"' USR1",
        *call,
        "SRUN_PID=$!",
        "# A trapped signal interrupts wait; keep waiting until srun is done.",
        "while true; do",
        '    wait "${SRUN_PID}"; STATUS=$?',
        '    kill -0 "${SRUN_PID}" 2>/dev/null || break',
        "done",
        'if [ -f "REQUEUE_${SLURM_JOB_ID}" ]; then',
        '    rm -f "REQUEUE_${SLURM_JOB_ID}"',
        '    scontrol requeue "${SLURM_JOB_ID}"',
        "fi",
        'exit "${STATUS}"',
    ]


def generate_sbatch_script(
    slurm_config,
    config_folder,
    n_experiments,
    max_concurrent_jobs,
    script,
    requeue=False,
) -> list[str]:
    lines = ["#!/bin/bash -l", ""]

    slurm_parameters = create_slurm_parameters(slurm_config)

    # Optional concurrency limit for the array:
    if max_concurrent_jobs is not None:
        array_spec = f"0-{n_experiments - 1}%{max_concurrent_jobs}"
    else:
        array_spec = f"0-{n_experiments - 1}"

    lines.append(f"#SBATCH --array={array_spec}")

    lines.extend(slurm_parameters)
    if requeue:
        lines.append("#SBATCH --requeue")
        # A requeued job keeps its id, so its log file name: append, or the
        # restart truncates the first segment's log (JobFileAppend is 0 on LEM
        # and entropy).
        lines.append("#SBATCH --open-mode=append")

    if script is not None and script != []:
        lines.extend(["", "#---------- SCRIPT ----------"])
        lines.extend(script)
        lines.extend(["#-------- SCRIPT END --------", ""])

    lines.extend(create_master_node_configuration())
    program_call = create_program_call(config_folder)
    lines.extend(wrap_for_requeue(program_call) if requeue else program_call)

    with open("exp.job", "w") as f:
        f.write("\n".join(lines))
