#!/usr/bin/env bash
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd) || exit
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec conda run --no-capture-output -n policy \
    python -u -m dexmani_policy.evaluate "$@"
