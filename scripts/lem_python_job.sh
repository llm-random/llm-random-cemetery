#!/bin/bash
# A Python command in the repo's LEM environment, set up as configs/_cluster/lem.yaml
# sets it up for a training job. For the CPU and evaluation jobs of
# documents/notes/context_extension.md (the long-document builder, eval_context.py,
# eval_probes.py), which run from a plain copy of the code, not through run_exp.py.
#
#   sbatch [Slurm options] scripts/lem_python_job.sh <code dir> <lock dir | -> <args>
#
# <args> go to python. With a lock directory, only the first job to start runs: the
# same work can be queued on two partitions and whichever starts first does it.
set -eo pipefail
CODE=$1
LOCK=$2
shift 2
if [ "$LOCK" != "-" ]; then
    if ! mkdir "$LOCK" 2>/dev/null; then
        echo "$LOCK exists: another job ran or runs this; exiting"
        exit 0
    fi
    echo "job ${SLURM_JOB_ID:-?} on $(hostname)" > "$LOCK/owner"
fi

export PROJECT_HOME_PATH=/lustre/pd03/plgrid/plgllmefficont3/nano
export HF_HOME=$PROJECT_HOME_PATH/hf_cache
export USER_HOME_PATH=$PROJECT_HOME_PATH/$USER
export HF_DATASETS_CACHE="$USER_HOME_PATH/hf_datasets"
export HF_MODULES_CACHE="$USER_HOME_PATH/hf_modules"
export HF_HUB_CACHE="$USER_HOME_PATH/hf_cache"
export HF_XET_CACHE="$USER_HOME_PATH/hf_xet"
export HF_DATASETS_TRUST_REMOTE_CODE=1
export HF_HUB_OFFLINE=1
export PIXI_HOME=$USER_HOME_PATH/pixi
export PATH="$HOME/.pixi/bin:$PATH"
export XDG_DATA_HOME="$USER_HOME_PATH/data"
export XDG_CACHE_HOME="$USER_HOME_PATH/cache"
export XDG_STATE_HOME="$USER_HOME_PATH/state"
export RATTLER_CACHE_DIR="$XDG_CACHE_HOME/rattler"
export PIXI_CACHE_DIR="$XDG_CACHE_HOME/pixi"
export TOKENIZERS_PARALLELISM=false

cd "$PIXI_HOME"
eval "$(pixi shell-hook)"
cd "$CODE"
echo "job ${SLURM_JOB_ID:-?} on $(hostname), code $(cat CODE_COMMIT 2>/dev/null || echo ?)"
exec python "$@"
