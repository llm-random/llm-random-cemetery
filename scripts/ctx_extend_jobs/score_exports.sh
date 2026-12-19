#!/bin/bash
# Score finished runs (documents/notes/context_extension.md, S3-S5): one 1-GPU job per
# export, at its own length, as the run left the model (no setting), with the 2k set
# and the probes. Usage: score_exports.sh <code commit dir name> <export dir>...
set -eo pipefail
D=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend
C=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery
CODE=$D/code/$1; shift
POOL=$C/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/export/6609552/0/step_3814/token_counts.pt
cd $CODE
for EXPORT in "$@"; do
    L=$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['common']['sequence_length'])" $EXPORT/config.yaml)
    ID=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['wandb']['run_id'])" $EXPORT/meta.json)
    sbatch -A plgllmefficont3 -p plgrid-lem-gpu-h100 --gres=gpu:hopper:1 --cpus-per-task=16 \
        --mem=228G --exclude=r16-11 -t 02:00:00 -J ctx_score_$ID -o $D/jobs/score_${ID}_%j.out \
        scripts/lem_python_job.sh $CODE - scripts/eval_settings.py \
        --export $EXPORT --out $D/eval --sequence-length $L \
        --data $D/data/long_eval_$L.u16 --token-counts $POOL --holdout2k --probes </dev/null
done
