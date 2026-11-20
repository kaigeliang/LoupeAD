#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
encoder=$1
card=$2
while ! test -s mvtec/verified.json; do sleep 10; done
if [[ "$encoder" != v3 ]]; then
    while ! test -s "visa/$encoder/seal.json"; do
        tmux has-session -t "=hc_xenc_$encoder" 2>/dev/null || test -s "visa/$encoder/seal.json" || exit 1
        sleep 5
    done
fi
bash job.sh "$encoder" mvtec "$card"
