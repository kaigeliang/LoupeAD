#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
gpu_uuid="$1"
shift
args=(--manifest public_mvtec/manifest.json --rgb /mnt/data/kaigeliang/hicrop_cross_encoder_20261119/mvtec/rgb --out public_mvtec/branches --categories)
until test -s public_mvtec/manifest.json; do sleep 10; done
bash worker.sh "$gpu_uuid" public_branches.py local "${args[@]}" "$@"
whole_categories=()
for category in "$@"; do
    case "$category" in
        carpet|leather|wood|grid) ;;
        *) whole_categories+=("$category") ;;
    esac
done
if (( ${#whole_categories[@]} )); then
    bash worker.sh "$gpu_uuid" public_branches.py whole "${args[@]}" "${whole_categories[@]}"
fi
