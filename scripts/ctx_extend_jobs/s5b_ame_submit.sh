#!/bin/bash
# S5b of documents/notes/context_extension.md, AME part: zero-shot at 8k of the h16
# grouped AME start exports (8qox0xs1 gqa, v9310pxn gqka; LEM, 4 GPUs in training,
# scored on 1), S2's five settings, with the 2k set and the probes. At h16 the heads
# whose 8k horizon is at least 2,048 are 10-15. One job per model.
set -eo pipefail
D=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend
C=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery
CODE=$D/code/${1:-a3eaef11}
POOL=$C/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/export/6609552/0/step_3814/token_counts.pt
cd $CODE
for EXPORT in $C/kv_ame_gqa_h16_lr8_v5_4gpu_2026-12-15_20-31-34/export/6609554/0/step_7629 \
              $C/kv_ame_gqka_h16_lr8_v5_4gpu_2026-12-15_20-32-45/export/6609555/0/step_7629; do
    ID=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['wandb']['run_id'])" $EXPORT/meta.json)
    sbatch -A plgllmefficont3 -p plgrid-lem-gpu-h100 --gres=gpu:hopper:1 --cpus-per-task=16 \
        --mem=228G --exclude=r16-11 -t 06:00:00 -J ctx_s5b_$ID -o $D/jobs/s5b_${ID}_%j.out \
        scripts/lem_python_job.sh $CODE - scripts/eval_settings.py \
        --export $EXPORT --out $D/eval --sequence-length 8193 \
        --data $D/data/long_eval_8193.u16 --token-counts $POOL --holdout2k --probes \
        --setting "--slopes trained" --setting "--slopes rebuilt" \
        --setting "--slopes rebuilt --tau-scale 1.25 --tau-min-horizon 2048" \
        --setting "--slopes rebuilt --tau-scale 1.5 --tau-min-horizon 2048" \
        --setting "--slopes rebuilt --tau-scale 2 --tau-min-horizon 2048" </dev/null
done
