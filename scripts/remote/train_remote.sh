#!/usr/bin/env bash
# Launch one run from the remote project directory.
set -euo pipefail

HOST=""
REPO=""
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
        --run) RUN="${2:?--run requires an absolute directory}"; shift 2 ;;
        --python) PYTHON="${2:?--python requires an absolute interpreter path}"; shift 2 ;;
        --gpu) GPU="${2:?--gpu requires one GPU id}"; shift 2 ;;
        --fg) FOREGROUND=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        --resume) RESUME=true; shift ;;
        --) shift; break ;;
        -*) echo "Unknown option: $1 (pass training arguments after --)" >&2; exit 1 ;;
        *) break ;;
    esac
done
[[ -n "$HOST" && "$REPO" == /* && "$RUN" == /* && "$PYTHON" == /* && "$GPU" =~ ^[0-9]+$ ]] || {
    echo "Usage: train_remote.sh --host HOST --repo ABS_DIR --run ABS_DIR --python ABS_FILE --gpu ID [--fg] [--dry-run] [--resume] -- [CONFIG] [ARGS...]" >&2; exit 1;
}
SESSION="dex_$(date +%Y%m%d_%H%M%S)_${RANDOM}_${RANDOM}"
COMMAND=(env "CUDA_VISIBLE_DEVICES=$GPU")
if $RESUME; then
    COMMAND+=("$PYTHON" -u -m dexmani_policy.training.resume --run "$RUN" "$@" --device cuda:0)
else
    CONFIG="${1:?Specify one fresh method config}"
    shift
    run_value="${RUN//\\/\\\\}"
    run_value="${run_value//\"/\\\"}"
    COMMAND+=("$PYTHON" -u -m dexmani_policy.train "--config-name=$CONFIG" "$@"
        "hydra.run.dir=\"$run_value\"" 'workspace.output_dir=${hydra:runtime.output_dir}' training.device=cuda:0)
fi
printf 'Host: %s\nProject: %s\nRun: %s\nSession: %s\n' "$HOST" "$REPO" "$RUN" "$SESSION"
if $DRY_RUN; then
    printf 'Command: '; printf '%q ' "${COMMAND[@]}"; printf '\n'
    exit 0
fi
printf -v repo_q '%q' "$REPO"
printf -v command_q '%q ' "${COMMAND[@]}"
if $FOREGROUND; then
    exec ssh -t -- "$HOST" "cd -- $repo_q && exec $command_q"
fi

LOG_DIR="${REPO%/}/logs"
LOG_PATH="$LOG_DIR/$SESSION.log"
printf -v log_dir_q '%q' "$LOG_DIR"
printf -v log_path_q '%q' "$LOG_PATH"
printf -v script_q '%q' "exec $command_q > $log_path_q 2>&1"
printf -v tmux_command_q '%q' "bash -c $script_q"
ssh -- "$HOST" "mkdir -p -- $log_dir_q && tmux -L dexmani_policy new-session -d -s $SESSION -c $repo_q $tmux_command_q"
printf 'Log: %s\n' "$LOG_PATH"
