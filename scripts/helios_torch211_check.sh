#!/usr/bin/env bash
# Does the dropless MoE (#205, #206) run on helios (GH200, linux-aarch64) with torch 2.11?
# helios is pinned to torch 2.6, which has no F.grouped_mm; this tries 2.11 in a throwaway env.
#
#   scripts/helios_torch211_check.sh           # ship the code, submit two jobs, return
#   scripts/helios_torch211_check.sh status    # queue state + the end of both logs
#
# Ships origin/pretraining-jm (with HEAD_REF merged in locally if set, nothing is pushed)
# plus data/, then submits, like update_pixi.py does:
#   torch211_install  CPU-only job: torch pin -> 2.11 for linux-aarch64, pixi install
#   torch211_check    1 GPU, starts only if the install succeeded: tiny runs + CPU tests
# Your helios PIXI_HOME is not touched: the env is built in the remote dir's .pixi.
# Env overrides: HELIOS_HOST, BASE, HEAD_REF, DATA_ROOT, TORCH_INDEX (e.g. .../whl/cu126).
set -euo pipefail

MODE="${1:-all}"
HOST="${HELIOS_HOST:-helios}"
BASE="${BASE:-origin/pretraining-jm}"
# an unmerged branch to test on top of BASE, e.g. HEAD_REF=origin/<pr branch>
HEAD_REF="${HEAD_REF:-}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}")"
# single quotes: $USER expands on helios
REMOTE_DIR='/net/storage/pr3/plgrid/plggllmeffi3/nano/pretraining/$USER/torch211_check/nano'
JOBS="torch211_install,torch211_check"

ship() {
    local data_root tmp
    # data/ and data_eval/ are gitignored, so they come from the main checkout
    data_root="${DATA_ROOT:-$(git -C "$SCRIPT_DIR" worktree list --porcelain | head -1 | cut -d' ' -f2-)}"
    for d in data data_eval; do
        [[ -d "$data_root/$d" ]] || { echo "error: no $data_root/$d (set DATA_ROOT)" >&2; exit 2; }
    done

    git -C "$SCRIPT_DIR" fetch -q origin
    tmp="$(mktemp -d)"
    trap "git -C '$SCRIPT_DIR' worktree remove --force '$tmp/src' 2>/dev/null; rm -rf '$tmp'" EXIT
    git -C "$SCRIPT_DIR" worktree add -q --detach "$tmp/src" "$BASE"
    if [[ -n "$HEAD_REF" ]]; then
        git -C "$tmp/src" -c user.name=check -c user.email=check@localhost merge -q --no-edit "$HEAD_REF"
        echo "merged $HEAD_REF ($(git -C "$SCRIPT_DIR" rev-parse --short "$HEAD_REF")) into $BASE"
    fi
    echo "shipping $BASE ($(git -C "$SCRIPT_DIR" rev-parse --short "$BASE"))${HEAD_REF:+ + $HEAD_REF}"

    git -C "$tmp/src" archive -o "$tmp/code.tar" HEAD
    tar -rf "$tmp/code.tar" -C "$data_root" data data_eval
    # this script may be uncommitted, so ship the copy being run
    tar -rf "$tmp/code.tar" -C "$SCRIPT_DIR/.." "scripts/$SCRIPT_NAME"

    # overwriting the dir under a running check would break it
    ssh "$HOST" "
        if squeue -h -u \$USER -n $JOBS | grep -q .; then
            echo 'error: a torch211 job is still queued or running; wait or scancel it first:' >&2
            squeue -u \$USER -n $JOBS >&2; exit 1
        fi
        mkdir -p $REMOTE_DIR && tar -x -C $REMOTE_DIR && echo shipped to $REMOTE_DIR
    " < "$tmp/code.tar"
}

submit() {
    ssh "$HOST" "
        cd $REMOTE_DIR || exit 1
        rm -f install.out check.out
        a=\$(sbatch --parsable -p plgrid-gpu-gh200 -c 8 --mem=16G -t 01:00:00 -J torch211_install \
            -o install.out --wrap 'bash -l scripts/$SCRIPT_NAME install') || exit 1
        b=\$(sbatch --parsable -p plgrid-gpu-gh200 --gres=gpu:1 -c 16 --mem=90G -t 00:45:00 -J torch211_check \
            -o check.out --dependency=afterok:\$a --kill-on-invalid-dep=yes \
            --wrap 'bash -l scripts/$SCRIPT_NAME run') || exit 1
        echo \"submitted: install \$a, then check \$b (only if the install succeeds)\"
        echo \"logs: \$PWD/install.out, \$PWD/check.out\"
    "
    echo "progress and results: bash $0 status"
}

status() {
    ssh "$HOST" "
        cd $REMOTE_DIR || exit 1
        squeue -u \$USER -n $JOBS -o '%.10i %.18j %.9T %.10M %R'
        for f in install.out check.out; do
            [ -f \$f ] && { echo; echo \"===== \$PWD/\$f (last 25 lines)\"; tail -n 25 \$f; }
        done
        true
    "
}

helios_env() {  # what a helios job sets up (configs/_cluster/helios.yaml), minus its PIXI_HOME env
    if type module &>/dev/null; then
        module load ML-bundle/25.04 > "$LOGS/module.log" 2>&1 || { cat "$LOGS/module.log"; exit 1; }
    else
        echo "warning: no module command, ML-bundle not loaded" >&2
    fi
    export PROJECT_HOME_PATH="$PLG_GROUPS_STORAGE/plggllmeffi3/nano/pretraining"
    export XDG_DATA_HOME="$PROJECT_HOME_PATH/data" XDG_CACHE_HOME="$PROJECT_HOME_PATH/cache" XDG_STATE_HOME="$PROJECT_HOME_PATH/state"
    export RATTLER_CACHE_DIR="$XDG_CACHE_HOME/rattler" UV_CACHE_DIR="$XDG_CACHE_HOME/uv" PIXI_CACHE_DIR="$XDG_CACHE_HOME/pixi"
    export HYDRA_FULL_ERROR=1 PATH="$HOME/.pixi/bin:$PATH"
}

install_env() {  # body of the torch211_install job
    local old new toml
    cd "$SCRIPT_DIR/.."
    LOGS="$PWD/check_logs"; mkdir -p "$LOGS"
    helios_env

    # the change #205 made for linux-64, now for linux-aarch64
    old='torch = { version = "==2.6", index = "https://download.pytorch.org/whl/cu126"}'
    new="torch = { version = \"==2.11.0\", index = \"$TORCH_INDEX\" }"
    toml="$(<pixi.toml)"
    printf '%s\n' "${toml/"$old"/"$new"}" > pixi.toml
    grep -qF "$new" pixi.toml || { echo "error: linux-aarch64 torch pin not found in pixi.toml" >&2; exit 2; }
    echo "linux-aarch64: $new"

    pixi install
    pixi run python -c 'import torch; print("installed torch", torch.__version__, "from", torch.__file__)'
}

RESULTS=()
check() {  # check <name> <cmd...>: run it, log it, record PASS/FAIL, keep going
    local name="$1"; shift
    echo "== $name"
    if "$@" > "$LOGS/$name.log" 2>&1; then
        RESULTS+=("PASS  $name")
    else
        RESULTS+=("FAIL  $name   ($LOGS/$name.log)")
        tail -15 "$LOGS/$name.log"
    fi
}

run() {  # body of the torch211_check job
    cd "$SCRIPT_DIR/.."
    LOGS="$PWD/check_logs"; mkdir -p "$LOGS"
    helios_env

    echo "PYTHONPATH=${PYTHONPATH:-}"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
    check env pixi run python -c '
import torch, torch.nn.functional as F
print("torch", torch.__version__, "cuda", torch.version.cuda, "from", torch.__file__)
assert torch.cuda.is_available(), "no CUDA device"
print(torch.cuda.get_device_name(), "sm", torch.cuda.get_device_capability())
assert hasattr(F, "grouped_mm"), "no F.grouped_mm"
'
    cat "$LOGS/env.log"

    # GPU runs through main.py: dense, dropless MoE, Muon on experts, flex document masking
    check gpu_dense pixi run python main.py --config-name tiny_local infrastructure.metric_logger.type=stdout
    for c in tiny_local_moe tiny_local_muon_moe tiny_local_document_masking; do
        check "gpu_$c" pixi run python main.py --config-path configs/jm/feature --config-name "$c"
    done

    # the CPU suite on Grace (aarch64); hygiene tests need git ls-files and test nothing platform-specific
    check cpu_pytest env CUDA_VISIBLE_DEVICES= pixi run python -m pytest -m "not gpu and not slow" -p no:cacheprovider \
        --ignore=tests/test_repo_hygiene.py
    tail -1 "$LOGS/cpu_pytest.log"

    echo; echo "===== summary"; printf '%s\n' "${RESULTS[@]}"
    if printf '%s\n' "${RESULTS[@]}" | grep -q '^FAIL'; then exit 1; fi
}

case "$MODE" in
    all) ship; submit ;;
    status) status ;;
    install) install_env ;;
    run) run ;;
    *) echo "usage: $0 [status]" >&2; exit 2 ;;
esac
