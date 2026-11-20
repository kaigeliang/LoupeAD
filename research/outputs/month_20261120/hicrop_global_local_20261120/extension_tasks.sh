#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
case "$1" in
  0|1|2)
    case "$1" in
      0) gpu=GPU-e22b1366-7f4d-0649-9f1e-851b1e48a672; cats=(candle fryum pcb1 pcb3);;
      1) gpu=GPU-476bf38b-039a-8a92-710e-ee85f58e7446; cats=(capsules macaroni1 pcb2 cashew);;
      2) gpu=GPU-1d1b60ab-704e-860f-1697-acc97aec66b1; cats=(pipe_fryum macaroni2 chewinggum pcb4);;
    esac
    until test -s checks/clef_rgb_entry.json; do sleep 15; done
    bash clef_worker.sh "$gpu" extension_decisions.py --categories "${cats[@]}"
    until test -s extension/metrics/seal.json; do sleep 15; done
    bash worker.sh cpu extension_eval.py common --categories "${cats[@]}"
    bash flow_worker.sh "$gpu" extension_eval.py native --categories "${cats[@]}"
    ;;
  seal)
    until test -d extension/predictions && test -d extension/decisions &&
      test "$(find extension/predictions -name complete.json | wc -l)" -eq 12 &&
      test "$(find extension/decisions -name complete.json | wc -l)" -eq 12; do sleep 20; done
    bash worker.sh cpu extension_eval.py seal
    until test -d extension/metrics/native && test "$(find extension/metrics/native -name '*.json' | wc -l)" -eq 12; do sleep 15; done
    bash worker.sh cpu extension_eval.py finish
    ;;
esac
