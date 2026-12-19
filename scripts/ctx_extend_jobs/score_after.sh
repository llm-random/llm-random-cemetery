#!/bin/bash
# Queue the scoring of a run that is still training (documents/notes/context_extension.md,
# S5d and S7): the jobs of score_exports.sh or score_controls.sh, held by Slurm until the
# run's job ends well (afterok) and dropped if it does not (--kill-on-invalid-dep). The
# export does not exist yet, so its W&B id (for the job's name) comes on the command line;
# the eval scripts read the id from the export when they run. Usage:
#   score_after.sh <code dir name> <run job id> <W&B id> <export> export
#   score_after.sh <code dir name> <run job id> <W&B id> <export> control "<setting>"
# "export": as the run left the model, at 8,193, with the 2k set and the probes
# (score_exports.sh for an 8k run). "control": the run's own 2k loss as trained, and 8k
# zero-shot with <setting>, with the probes, in two jobs (score_controls.sh).
set -eo pipefail
D=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend
C=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery
CODE=$D/code/$1
JOB=$2
ID=$3
EXPORT=$4
MODE=$5
SETTING=$6
POOL=$C/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/export/6609552/0/step_3814/token_counts.pt
SBATCH=(-A plgllmefficont3 -p plgrid-lem-gpu-h100 --gres=gpu:hopper:1 --cpus-per-task=16
        --mem=228G --exclude=r16-11 --dependency=afterok:$JOB --kill-on-invalid-dep=yes)
cd $CODE
case $MODE in
export)
    sbatch "${SBATCH[@]}" -t 02:00:00 -J ctx_score_$ID -o $D/jobs/score_${ID}_%j.out \
        scripts/lem_python_job.sh $CODE - scripts/eval_settings.py \
        --export $EXPORT --out $D/eval --sequence-length 8193 \
        --data $D/data/long_eval_8193.u16 --token-counts $POOL --holdout2k --probes </dev/null
    ;;
control)
    test -n "$SETTING" || { echo "control needs a setting" >&2; exit 1; }
    sbatch "${SBATCH[@]}" -t 01:00:00 -J ctx_ctl2k_$ID -o $D/jobs/score_${ID}_2k_%j.out \
        scripts/lem_python_job.sh $CODE - scripts/eval_context.py \
        --export $EXPORT --out $D/eval --holdout2k </dev/null
    sbatch "${SBATCH[@]}" -t 02:00:00 -J ctx_ctl8k_$ID -o $D/jobs/score_${ID}_8k_%j.out \
        scripts/lem_python_job.sh $CODE - scripts/eval_settings.py \
        --export $EXPORT --out $D/eval --sequence-length 8193 \
        --data $D/data/long_eval_8193.u16 --token-counts $POOL --probes \
        --setting "$SETTING" </dev/null
    ;;
*)
    echo "mode: export or control" >&2
    exit 1
    ;;
esac
