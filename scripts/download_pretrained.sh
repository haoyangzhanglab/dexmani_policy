#!/usr/bin/env bash
set -eu

usage() {
    echo "Usage: ${0##*/} [dinov2|dinov3|siglip] (default: dinov2)"
    exit "$1"
}

download() {
    local repo=$1 name=$2 script directory file cli
    local missing=() empty=()
    shift 2

    script=$(realpath -- "$0")
    directory=${script%/*/*}/data/pretrained/$name

    for file in config.json model.safetensors "$@"; do
        if [[ ! -f "$directory/$file" ]]; then
            missing+=("$file")
        elif [[ ! -s "$directory/$file" ]]; then
            empty+=("$file")
        fi
    done

    cli=hf
    command -v hf >/dev/null || cli=huggingface-cli
    if (( ${#missing[@]} )); then
        "$cli" download "$repo" "${missing[@]}" --local-dir "$directory" >/dev/null
    fi
    # Override stale metadata only for empty files, preserving other partial downloads.
    if (( ${#empty[@]} )); then
        "$cli" download "$repo" "${empty[@]}" --local-dir "$directory" --force-download >/dev/null
    fi

    # A snapshot can omit files that are absent from the remote repository.
    for file in "${missing[@]}" "${empty[@]}"; do
        [[ -f "$directory/$file" && -s "$directory/$file" ]] && continue
        echo "Missing or empty file: $directory/$file" >&2
        exit 1
    done
    printf '%s\n' "$directory"
}

(( $# <= 1 )) || usage 2 >&2
case ${1-dinov2} in
    dinov2) download facebook/dinov2-small dinov2-small ;;
    dinov3) download timm/vit_small_patch16_dinov3.lvd1689m dinov3-small LICENSE.md ;;
    siglip) download google/siglip-base-patch16-224 siglip-base-patch16-224 preprocessor_config.json README.md ;;
    -h|--help) usage 0 ;;
    *) usage 2 >&2 ;;
esac
