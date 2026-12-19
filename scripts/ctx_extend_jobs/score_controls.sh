#!/bin/bash
# Score the controls (documents/notes/context_extension.md, S4 step 3 and S5d): at 2k
# as trained (--holdout2k at the control's own length), and at 8k, zero-shot, with
# the start setting its family's extensions used, with the probes. Two 1-GPU jobs per
# control, on LEM. Usage:
#   score_controls.sh <code dir name> "<setting>" <export>...
# with the setting "--slopes rebuilt" (AME) or "--rope-base 500000" (dense, ABF).
set -eo pipefail
D=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend
C=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery
CODE=$D/code/$1
SETTING=$2
shift 2
POOL=$C/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/export/6609552/0/step_3814/token_counts.pt
SBATCH=(-A plgllmefficont3 -p plgrid-lem-gpu-h100 --gres=gpu:hopper:1 --cpus-per-task=16
        --mem=228G --exclude=r16-11)
cd $CODE
for EXPORT in "$@"; do
    ID=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['wandb']['run_id'])" $EXPORT/meta.json)
    sbatch "${SBATCH[@]}" -t 01:00:00 -J ctx_ctl2k_$ID -o $D/jobs/score_${ID}_2k_%j.out \
        scripts/lem_python_job.sh $CODE - scripts/eval_context.py \
        --export $EXPORT --out $D/eval --holdout2k </dev/null
    sbatch "${SBATCH[@]}" -t 02:00:00 -J ctx_ctl8k_$ID -o $D/jobs/score_${ID}_8k_%j.out \
        scripts/lem_python_job.sh $CODE - scripts/eval_settings.py \
        --export $EXPORT --out $D/eval --sequence-length 8193 \
        --data $D/data/long_eval_8193.u16 --token-counts $POOL --probes \
        --setting "$SETTING" </dev/null
done
