#!/usr/bin/env bash
# Update source files in the remote project directory.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HOST="${1:-}"
DEST="${2:-}"
DEST="${DEST%/}"
[[ $# -eq 2 && -n "$HOST" && "$DEST" == /* && "$DEST" != / ]] || {
    echo "Usage: sync_code.sh HOST ABSOLUTE_DIRECTORY" >&2; exit 1;
}
printf -v destination_q '%q' "$DEST"
ssh -- "$HOST" "bash -s -- $destination_q" <<'BASH'
set -euo pipefail
mkdir -p -- "$1"
BASH
cd "$PROJECT_ROOT"
rsync -azs --no-links --prune-empty-dirs --progress \
    --exclude='.*' --exclude='*.zarr/' --exclude='checkpoints/' \
    --include='*/' --include='*.py' --include='*.yaml' --include='*.sh' \
    --include='pyproject.toml' --include='requirements.txt' --include='README.md' --exclude='*' \
    -- dexmani_policy scripts tests pyproject.toml requirements.txt README.md "$HOST:$DEST/"
