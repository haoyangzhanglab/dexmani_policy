#!/usr/bin/env bash
# Launch one explicit run from a retained source snapshot.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
HOST=""
REPO=""
DATA_ROOT=""
RUN=""
PYTHON=""
GPU=""
FOREGROUND=false
DRY_RUN=false
RESUME=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST="${2:?--host requires a value}"; shift 2 ;;
        --repo) REPO="${2:?--repo requires an absolute directory}"; shift 2 ;;
        --data-root) DATA_ROOT="${2:?--data-root requires an absolute directory}"; shift 2 ;;
        --run) RUN="${2:?--run requires an absolute directory}"; shift 2 ;;
        --python) PYTHON="${2:?--python requires an absolute interpreter path}"; shift 2 ;;
        --gpu) GPU="${2:?--gpu requires one GPU id}"; shift 2 ;;
        --fg) FOREGROUND=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        --resume) RESUME=true; shift ;;
        --) shift; break ;;
        *) break ;;
    esac
done
[[ -n "$HOST" && "$REPO" == /* && "$DATA_ROOT" == /* && "$RUN" == /* && "$PYTHON" == /* && "$GPU" =~ ^[0-9]+$ ]] || {
    echo "Usage: train_remote.sh --host HOST --repo ABS_DIR --data-root ABS_DIR --run ABS_DIR --python ABS_FILE --gpu ID [--fg] [--dry-run] [--resume] -- [CONFIG] [ARGS...]" >&2; exit 1;
}
SESSION="dex_$(date +%Y%m%d_%H%M%S)_${RANDOM}_${RANDOM}"
COMMAND=(env "CUDA_VISIBLE_DEVICES=$GPU")
if $RESUME; then
    SOURCE=""
    COMMAND+=("$PYTHON" -u -m dexmani_policy.training.resume --run "$RUN" "$@" --device cuda:0)
else
    SOURCE="${REPO%/}/outputs/remote_sources/$SESSION"
    CONFIG="${1:?Specify one fresh method config}"
    shift
    source_root="$SCRIPT_DIR/../.."
    git_commit=""
    git_dirty=""
    if [[ -e "$source_root/.git" ]] && command -v git >/dev/null; then
        git_commit="$(git -C "$source_root" rev-parse --verify --quiet HEAD)" || git_commit=""
        status="$(git -C "$source_root" status --porcelain --untracked-files=normal)"
        git_dirty=false
        if [[ -n "$status" ]]; then git_dirty=true; fi
    fi
    COMMAND+=("DEXMANI_POLICY_GIT_COMMIT=$git_commit" "DEXMANI_POLICY_GIT_DIRTY=$git_dirty")
    run_value="${RUN//\\/\\\\}"
    run_value="${run_value//\"/\\\"}"
    COMMAND+=("DEXMANI_POLICY_REMOTE_SOURCE=$HOST:$SOURCE" "$PYTHON" -u -m dexmani_policy.train "--config-name=$CONFIG" "$@" "hydra.run.dir=\"$run_value\"" training.device=cuda:0
        '++remote_source=${oc.env:DEXMANI_POLICY_REMOTE_SOURCE}')
fi
printf 'Host: %s\nSource: %s\nRun: %s\nSession: %s\n' "$HOST" "${SOURCE:-saved in $RUN/config.yaml}" "$RUN" "$SESSION"
if $DRY_RUN; then
    printf 'Command: '; printf '%q ' "${COMMAND[@]}"; printf '\n'
    exit 0
fi
if ! $RESUME; then
    bash "$SCRIPT_DIR/sync_code.sh" "$HOST" "$SOURCE"
fi
printf -v launch_args '%q ' "$SOURCE" "$DATA_ROOT" "$REPO" "$PYTHON" "$SESSION" "$FOREGROUND" "$RUN" "${COMMAND[@]}"
ssh "$HOST" "bash -s -- $launch_args" <<'BASH'
set -euo pipefail
source_dir="$1"; data_root="$2"; repo="$3"; interpreter="$4"; session="$5"; foreground="$6"; run="$7"
shift 7
if [[ -z "$source_dir" ]]; then
    remote_source="$("$interpreter" -c 'import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1]).remote_source)' "$run/config.yaml")"
    source_dir="/${remote_source#*:/}"
else
    for name in robot_data data; do
        ln -s -- "$data_root/$name" "$source_dir/$name"
    done
fi
cd "$source_dir"
if [[ "$foreground" == true ]]; then
    exec "$@"
fi
mkdir -p "$repo/logs"
printf -v command_q '%q ' "$@"
printf -v log_q '%q' "$repo/logs/$session.log"
printf -v script_q '%q' "exec $command_q > $log_q 2>&1"
tmux -L dexmani_policy new-session -d -s "$session" -c "$source_dir" "bash -c $script_q"
printf 'Log: %s\n' "$repo/logs/$session.log"
BASH
