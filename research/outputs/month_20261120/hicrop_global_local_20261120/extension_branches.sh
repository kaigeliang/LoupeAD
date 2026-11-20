#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
gpu="$1"
shift
args=(--categories "$@" --manifest extension/manifest.json --rgb /mnt/data/kaigeliang/hiad_course_20261117/data --out extension/branches)
bash worker.sh "$gpu" public_branches.py local "${args[@]}"
bash worker.sh "$gpu" public_branches.py whole "${args[@]}" --batch 3
