#!/usr/bin/env bash
# Mirror source files in the remote project directory.
set -euo pipefail

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then
    DRY_RUN=1
    shift
fi
HOST="${1:-}"
DEST="${2:-}"
if [[ $# -ne 2 || -z $HOST || $DEST != /* || $DEST == / || $DEST/ == */../* ]]; then
    echo "Usage: sync_code.sh [--dry-run] HOST ABSOLUTE_DIRECTORY" >&2
    exit 1
fi

SOURCE_DIRS=(dexmani_policy scripts tests)
printf -v remote_args ' %q' "$DEST" "$DRY_RUN" "${SOURCE_DIRS[@]}"
DEST=$(ssh -- "$HOST" "bash -s --$remote_args" <<'BASH'
set -euo pipefail
dest=$(realpath -m -- "$1")
dry_run=$2
shift 2
if [[ $dest == / ]]; then
    echo "Project directory $1 resolves to /" >&2
    exit 1
fi
for directory; do
    path=$dest/$directory
    if [[ -L $path || ( -e $path && ! -d $path ) ]]; then
        echo "Managed source path must be a real directory: $path" >&2
        exit 1
    fi
done
if (( ! dry_run )); then mkdir -p -- "$dest"; fi
printf '%s\n' "$dest"
BASH
)

# Consecutive source edits can have the same size and second-resolution mtime.
OPTIONS=(-azsi --modify-window=-1)
if (( DRY_RUN )); then OPTIONS+=(--dry-run); fi
cd "$PROJECT_ROOT"
# Explicit directory arguments keep the deletion scan inside those directories.
rsync "${OPTIONS[@]}" --delete --exclude=__pycache__/ -- "${SOURCE_DIRS[@]}" "$HOST:$DEST/"
exec rsync "${OPTIONS[@]}" -- pyproject.toml requirements.txt README.md "$HOST:$DEST/"
