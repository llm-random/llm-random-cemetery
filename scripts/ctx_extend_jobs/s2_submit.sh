#!/bin/bash
# S2 of documents/notes/context_extension.md: zero-shot at 8k on the four h12 start
# exports, every setting of the plan, with the 2k set and the probes. One job per model.
set -eo pipefail
D=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend
C=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery
CODE=$D/code/a3eaef11
POOL=$C/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/export/6609552/0/step_3814/token_counts.pt
COMMON=(--out $D/eval --sequence-length 8193 --data $D/data/long_eval_8193.u16
        --token-counts $POOL --holdout2k --probes)
SBATCH=(-A plgllmefficont3 -p plgrid-lem-gpu-h100 --gres=gpu:hopper:1 --cpus-per-task=16
        --mem=228G --exclude=r16-11 -t 05:00:00)
AME_SETTINGS=(--setting "--slopes trained" --setting "--slopes rebuilt"
  --setting "--slopes rebuilt --tau-scale 1.25 --tau-min-horizon 2048"
  --setting "--slopes rebuilt --tau-scale 1.5 --tau-min-horizon 2048"
  --setting "--slopes rebuilt --tau-scale 2 --tau-min-horizon 2048")
DENSE_SETTINGS=(--setting ""
  --setting "--rope-scaling '{\"type\": \"linear\", \"factor\": 4}'"
  --setting "--rope-scaling '{\"type\": \"llama3\", \"factor\": 4, \"original_max_position_embeddings\": 2048, \"low_freq_factor\": 1, \"high_freq_factor\": 4}'"
  --setting "--rope-base 500000")
cd $CODE
submit() { # <name> <export> <settings...>
    local name=$1 export=$2; shift 2
    sbatch "${SBATCH[@]}" -J ctx_s2_$name -o $D/jobs/s2_${name}_%j.out \
        scripts/lem_python_job.sh $CODE - scripts/eval_settings.py \
        --export $export "${COMMON[@]}" "$@" </dev/null
}
submit f61hxi18 $D/start/f61hxi18/export/step_3814 "${AME_SETTINGS[@]}"
submit oqir5gzy $C/kv_ame_gqka_h12_lr8_v5_2026-12-15_20-32-10/export/6609553/0/step_3814 "${AME_SETTINGS[@]}"
submit 0tr5d8zk $C/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/export/6609552/0/step_3814 "${AME_SETTINGS[@]}"
submit mn4us9qy $C/gate_dense_h12_Aelem_sig_lr7_v3_2026-12-02_21-41-16/export/6493100/0/step_3814 "${DENSE_SETTINGS[@]}"
