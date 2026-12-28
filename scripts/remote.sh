#!/usr/bin/env bash
set -eu

HOST=dexserver
REPO=/home/zjuri/zhy/dexmani_policy
PYTHON=/home/zjuri/.conda/envs/dex_policy/bin/python

# Keep worker sockets on local storage to avoid busy .nfs files at shutdown.
REMOTE_TMPDIR=/tmp
GPU=${GPU:-0}

CDPATH= cd -- "$(dirname -- "$0")/.."

usage() {
    echo 'Usage: ./scripts/remote.sh sync
       ./scripts/remote.sh train POLICY TASK [OVERRIDES...]
       ./scripts/remote.sh resume RUN [ARGS...]
       ./scripts/remote.sh data PATH
       ./scripts/remote.sh pull RUN [--all]
       ./scripts/remote.sh log RUN' >&2
    exit 2
}

# Quote each argument for the command string SSH passes to the remote shell.
remote() {
    local directory command
    printf -v directory '%q' "$REPO/$1"
    shift
    printf -v command '%q ' "$@"
    ssh "$HOST" "cd -- $directory && $command"
}

sync_code() {
    # Scope --delete to code directories so datasets and runs survive a sync.
    rsync -azs --modify-window=-1 --relative --delete --itemize-changes \
        --omit-dir-times --no-implied-dirs --filter='hide __pycache__/' -- \
        dexmani_policy/ scripts/ pyproject.toml requirements.txt \
        README.md UPGRADE.md data/README.md SSH服务器训练部署.md \
        "$HOST:$REPO/"
    printf 'Synced %s -> %s:%s\n' "$PWD" "$HOST" "$REPO"
}

launch() {
    local run=$1 redirect=$2 session command logfile
    shift 2

    session=${run#experiments/}
    session=${session//[^a-zA-Z0-9_-]/_}

    printf -v command '%q ' env "TMPDIR=$REMOTE_TMPDIR" "CUDA_VISIBLE_DEVICES=$GPU" "RUN=$run" \
        "$PYTHON" -u -m "$@"
    printf -v logfile '%q' "$run/train.log"

    remote "$run" tmux -L dexmani_policy new-session -d -s "$session" -c "$REPO" \
        bash -c "exec $command $redirect $logfile 2>&1"
    printf 'HOST=%q\nGPU=%q\nRUN=%q\nSESSION=%q\n' "$HOST" "$GPU" "$run" "$session"
}

train() {
    [[ $# -ge 2 && -n $2 ]] || usage
    local policy=$1 task=$2
    if [[ ! -f dexmani_policy/configs/$policy.yaml ]]; then
        printf 'Policy config not found: %s\n' "$policy" >&2
        exit 2
    fi

    local name=${NAME:-$(date +%Y-%m-%d_%H-%M-%S)_gpu$GPU}
    local run="experiments/$policy/$task/$name"
    [[ /$run/ != */../* ]] || usage
    shift 2

    sync_code

    # Fail on an existing run before '>' can truncate its log.
    remote . bash -c 'mkdir -p -- "${1%/*}" && mkdir -- "$1"' bash "$run"
    launch "$run" '>' dexmani_policy.train "--config-name=$policy" "$@" "task_name=$task" \
        'hydra.run.dir=${oc.env:RUN}' training.device=cuda:0
}

if [[ ${1:-} == sync ]]; then
    (( $# == 1 )) || usage
    sync_code
    exit
fi

(( $# >= 2 )) || usage
cmd=$1
path=${2#./}
path=${path%/}
[[ -n $path && $path != /* && /$path/ != */../* ]] || usage
shift 2

case "$cmd" in
    train) train "$path" "$@" ;;

    resume)
        sync_code
        launch "$path" '>>' dexmani_policy.resume "$@" --run "$path" --device cuda:0
        ;;

    data)
        [[ $# == 0 && -d $path ]] || usage
        remote . mkdir -p -- "$path"
        rsync -as --modify-window=-1 --partial-dir=.rsync-partial --info=progress2 -- \
            "./$path/" "$HOST:$REPO/$path/"
        ;;

    pull)
        if (( $# == 0 )); then
            filters=(
                --include='/config.yaml' --include='/metrics.jsonl' --include='/train.log'
                --include='/codebook.npz' --include='/encoder.pt'
                --include='/checkpoints/' --include='/checkpoints/latest.pt'
                --exclude='*'
            )
        elif [[ $# == 1 && $1 == --all ]]; then
            filters=(--exclude='.dexmani-publish-*')
        else
            usage
        fi

        mkdir -p -- "$path"
        rsync -as --modify-window=-1 --partial-dir=.rsync-partial --info=progress2 \
            "${filters[@]}" -- "$HOST:$REPO/$path/" "./$path/"
        ;;

    log)
        (( $# == 0 )) || usage
        remote "$path" tail -n 50 -F -- train.log
        ;;

    *) usage ;;
esac
