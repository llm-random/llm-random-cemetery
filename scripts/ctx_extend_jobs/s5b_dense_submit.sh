#!/bin/bash
# S5b of documents/notes/context_extension.md, dense part: zero-shot at 8k of S5a's
# dense v6 h16 export (s6i0dv6j, LEM), with plain RoPE and with ABF (table 2's
# method), with the 2k set and the probes. One job.
set -eo pipefail
D=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend
C=/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery
CODE=$D/code/${1:-a3eaef11}
POOL=$C/kv_ame_gqa_h12_lr8_v5_2026-12-15_20-31-11/export/6609552/0/step_3814/token_counts.pt
EXPORT=$C/std_dense_h16_lr7_v6_4gpu_2026-12-19_05-42-40/export/6638028/0/step_7629
cd $CODE
sbatch -A plgllmefficont3 -p plgrid-lem-gpu-h100 --gres=gpu:hopper:1 --cpus-per-task=16 \
    --mem=228G --exclude=r16-11 -t 03:00:00 -J ctx_s5b_s6i0dv6j -o $D/jobs/s5b_s6i0dv6j_%j.out \
    scripts/lem_python_job.sh $CODE - scripts/eval_settings.py \
    --export $EXPORT --out $D/eval --sequence-length 8193 \
    --data $D/data/long_eval_8193.u16 --token-counts $POOL --holdout2k --probes \
    --setting "" --setting "--rope-base 500000" </dev/null
