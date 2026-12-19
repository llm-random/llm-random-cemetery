#!/bin/bash
# S2 for f61hxi18 again (6637980 failed at the 2k set): its export was trained on
# entropy, so its config names entropy's FineWeb; LEM's copy is given instead.
set -eo pipefail
D=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend
C=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery
CODE=$D/code/a3eaef11
POOL=$C/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/export/6609552/0/step_3814/token_counts.pt
cd $CODE
sbatch -A plgllmefficont3 -p plgrid-lem-gpu-h100 --gres=gpu:hopper:1 --cpus-per-task=16 \
    --mem=228G --exclude=r16-11 -t 05:00:00 -J ctx_s2_f61hxi18 -o $D/jobs/s2_f61hxi18_%j.out \
    scripts/lem_python_job.sh $CODE - scripts/eval_settings.py \
    --export $D/start/f61hxi18/export/step_3814 \
    --out $D/eval --sequence-length 8193 --data $D/data/long_eval_8193.u16 \
    --token-counts $POOL --holdout2k --probes \
    --context-options "--holdout-eval-path /lustre/pd01/plgrid/plgllmefficont2/crewtool/proba2/fineweb-edu/train/train" \
    --setting "--slopes trained" --setting "--slopes rebuilt" \
    --setting "--slopes rebuilt --tau-scale 1.25 --tau-min-horizon 2048" \
    --setting "--slopes rebuilt --tau-scale 1.5 --tau-min-horizon 2048" \
    --setting "--slopes rebuilt --tau-scale 2 --tau-min-horizon 2048" </dev/null
