#!/usr/bin/env bash
# Pull one stopped/completed run.
set -euo pipefail

HOST=""
REMOTE_RUN=""
LOCAL_RUN=""
DRY_RUN=false
OPTIONS=(-avs --progress --exclude='.dexmani-publish-*')
WANDB_EXCLUDE=(--exclude='wandb/')
while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST="${2:?--host requires a value}"; shift 2 ;;
        --remote-run) REMOTE_RUN="${2:?--remote-run requires an absolute directory}"; shift 2 ;;
        --local-run) LOCAL_RUN="${2:?--local-run requires a directory}"; shift 2 ;;
        --dry-run) DRY_RUN=true; OPTIONS+=(--dry-run); shift ;;
        --with-wandb) WANDB_EXCLUDE=(); shift ;;
        *) echo "Usage: sync_down.sh --host HOST --remote-run ABS_DIR --local-run DIR [--dry-run] [--with-wandb]" >&2; exit 1 ;;
    esac
done
[[ -n "$HOST" && "$REMOTE_RUN" == /* && "$REMOTE_RUN" != / && -n "$LOCAL_RUN" ]] || { echo "Explicit --host, absolute --remote-run and --local-run are required" >&2; exit 1; }
REMOTE_PATH="$HOST:${REMOTE_RUN%/}/"
LOCAL_PATH="${LOCAL_RUN%/}/"
if ! $DRY_RUN; then
    mkdir -p -- "$(dirname -- "$LOCAL_PATH")"
fi
printf 'Remote: %s\nLocal: %s\n' "$REMOTE_PATH" "$LOCAL_PATH"
exec rsync "${OPTIONS[@]}" "${WANDB_EXCLUDE[@]}" -- "$REMOTE_PATH" "$LOCAL_PATH"
