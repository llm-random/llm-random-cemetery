#!/bin/bash
# Two-halves submit of a configs/ctx_extend config from the ctx_extend worktree.
# usage: [DEPEND=afterok:<job id>] submit_ctx.sh <config name> [hydra overrides...]
# DEPEND holds the run until that job ends well, and drops it if it does not.
# Local half: run_exp composes, checks and pushes the cemetery branch with no secrets in
# the environment (exp.job keeps the placeholders commented out), then stops. Cluster
# half: clone the branch on LEM and sbatch it with the W&B key read from stdin.
set -eo pipefail
WT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$WT"
if [ -n "$(git status --porcelain)" ]; then echo "worktree not clean" >&2; exit 1; fi
test -n "$WANDB_API_KEY" || { echo "no WANDB_API_KEY in the environment" >&2; exit 1; }
if [ -n "$DEPEND" ] && ! [[ "$DEPEND" =~ ^afterok:[0-9]+$ ]]; then
    echo "DEPEND must be afterok:<job id>" >&2
    exit 1
fi
DEP=${DEPEND:+--dependency=$DEPEND --kill-on-invalid-dep=yes}
OUT=$(env -u WANDB_API_KEY -u HF_TOKEN python - --config-path "$WT/configs/${CFG_DIR:-ctx_extend}" --config-name "$@" 2>&1 <<'EOF'
import sys
sys.argv[0] = "run_exp.py"
import run_exp
_orig = run_exp.version_code
def _version_code(**kwargs):
    branch = _orig(**kwargs)
    print(f"CEMETERY_BRANCH={branch}", flush=True)
    raise SystemExit(0)
run_exp.version_code = _version_code
run_exp.submit_experiment()
EOF
) || { echo "$OUT" | tail -30; exit 1; }
echo "$OUT" | grep -v "^\s*$" | tail -6
B=$(echo "$OUT" | sed -n 's/^CEMETERY_BRANCH=//p')
test -n "$B" || { echo "no branch" >&2; exit 1; }
if [ -n "$(git status --porcelain)" ]; then echo "worktree not clean after the local half" >&2; git status --short >&2; fi
C='/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/llmrandom_cemetery' # expanded on LEM
timeout 300 ssh lem "cd $C && git clone -q --depth 1 -b $B git@github.com:llm-random/llm-random-cemetery.git $B && grep -c PLACEHOLDER $B/exp.job; grep -n 'SBATCH' $B/exp.job"
printf '%s\n' "$WANDB_API_KEY" | timeout 120 ssh lem "IFS= read -r WANDB_API_KEY; export WANDB_API_KEY; cd $C/$B && sbatch $DEP exp.job </dev/null"
echo "BRANCH $B"
