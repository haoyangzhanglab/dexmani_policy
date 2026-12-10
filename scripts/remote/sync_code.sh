#!/usr/bin/env bash
# Mirror source files in the remote project directory.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then
    DRY_RUN=1
    shift
fi
HOST="${1:-}"
DEST="${2:-}"
while [[ $DEST == */ || $DEST == */. ]]; do DEST=${DEST%/*}; done
[[ $# -eq 2 && -n "$HOST" && "$DEST" == /* && "$DEST/" != */../* ]] || {
    echo "Usage: sync_code.sh [--dry-run] HOST ABSOLUTE_DIRECTORY" >&2; exit 1;
}

# Explicit directory arguments limit rsync's receiver-side deletion scan.
SOURCES=(dexmani_policy scripts tests pyproject.toml requirements.txt README.md)
PROTECTED=('.*' '*.zarr' __pycache__ data robot_data pretrained weights checkpoints
    experiments videos replay replays logs outputs results wandb _wandb)
printf -v remote_args ' %q' "$DEST" "$DRY_RUN" "${SOURCES[@]}" -- "${PROTECTED[@]}"
readarray -d '' -t symlinks < <(ssh -- "$HOST" "bash -s --$remote_args" <<'BASH'
set -euo pipefail
destination=$1
dry_run=$2
shift 2
if [[ -L $destination ]]; then
    echo "Project directory is a symlink: $destination" >&2
    exit 1
fi
if [[ ! -d $destination ]]; then
    if [[ $dry_run == 1 ]]; then exit 0; fi
    mkdir -p -- "$destination"
fi
cd -P -- "$destination"
if [[ $PWD == / ]]; then
    echo "Project directory $destination resolves to /" >&2
    exit 1
fi

paths=()
until [[ $1 == -- ]]; do
    if [[ -e $1 || -L $1 ]]; then paths+=("$1"); fi
    shift
done
shift
prune=()
for pattern; do prune+=(-name "$pattern" -o); done
if (( ${#paths[@]} )); then
    find -P "${paths[@]}" \( "${prune[@]}" -false \) -prune -o -type l -print0
fi
BASH
)
wait "$!"

# Consecutive source edits can have the same size and second-resolution mtime.
OPTIONS=(-azs --modify-window=-1 --no-links --prune-empty-dirs --delete --itemize-changes)
if (( DRY_RUN )); then OPTIONS+=(--dry-run); fi
for pattern in "${PROTECTED[@]}"; do OPTIONS+=(--exclude="$pattern"); done
for path in "${symlinks[@]}"; do
    # An exclusion both protects the receiver link and hides a matching source path.
    if [[ $path == *'*'* || $path == *'?'* || $path == *'['* ]]; then
        path=${path//\\/\\\\}
        path=${path//\*/\\*}
        path=${path//\?/\\?}
        path=${path//\[/\\[}
    fi
    OPTIONS+=(--exclude="/$path")
done
cd "$PROJECT_ROOT"
rsync "${OPTIONS[@]}" \
    --include='*/' --include='*.py' --include='*.yaml' --include='*.sh' \
    --include='pyproject.toml' --include='requirements.txt' --include='README.md' --exclude='*' \
    -- "${SOURCES[@]}" "$HOST:$DEST/"
