#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")/.."

policy=${1:?Usage: ./scripts/train_dexjoco.sh POLICY [TASK ...]}
shift
if (( $# == 0 )); then
    set -- water_plant hammer_nail pick_bucket fold_glasses pinch_tongs click_mouse
fi

run_training() {
    # Bash defers traps for foreground commands and ignores SIGINT in background jobs.
    (trap - INT; exec python -m "$@") &
    local pid=$!
    trap 'kill -INT "$pid"; wait "$pid"' INT
    trap 'kill -TERM "$pid"; wait "$pid"' TERM
    wait "$pid"
    trap - INT TERM
}

for task in "$@"; do
    args=("task_name=$task")
    if [[ $task == click_mouse ]]; then
        args+=("zarr_path=robot_data/dexjoco/ego_right/$task.zarr")
    fi
    if [[ $policy == dqrise ]]; then
        vq_run="experiments/pretrain/vqvae/$task/$(date +%Y-%m-%d_%H-%M-%S)_allegro"
        run_training dexmani_policy.training.pretrain.hand_prior.vqvae \
            --config pretrain/hand_prior/vqvae_allegro "${args[@]}" workspace.output_dir="$vq_run"
        args+=("initialization.codebook=$vq_run/codebook.npz")
    fi
    run_training dexmani_policy.train --config-name="$policy" +eval=dexjoco_env "${args[@]}"
done
