#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
case "$1" in
  align)
    until test -f flow/env.installed; do sleep 10; done
    bash flow_worker.sh cpu flow_eval.py align visa
    bash flow_worker.sh cpu flow_eval.py align mvtec
    ;;
  0|1|2)
    case "$1" in
      0) gpu=GPU-e22b1366-7f4d-0649-9f1e-851b1e48a672; v=(candle fryum pcb1 pcb3); m=(bottle grid metal_nut tile transistor);;
      1) gpu=GPU-476bf38b-039a-8a92-710e-ee85f58e7446; v=(capsules macaroni1 pcb2 cashew); m=(cable hazelnut pill toothbrush zipper);;
      2) gpu=GPU-1d1b60ab-704e-860f-1697-acc97aec66b1; v=(pipe_fryum macaroni2 chewinggum pcb4); m=(capsule carpet leather screw wood);;
    esac
    until test -s flow/visa/alignment.json; do sleep 10; done
    bash flow_worker.sh "$gpu" flow_eval.py evaluate visa --categories "${v[@]}"
    until test -s flow/mvtec/alignment.json && test -s public_mvtec/metrics/seal.json; do sleep 15; done
    bash flow_worker.sh "$gpu" flow_eval.py evaluate mvtec --categories "${m[@]}"
    ;;
  finish)
    for d in visa mvtec; do
      n=12
      if test "$d" = mvtec; then n=15; fi
      until test -d "flow/$d/cells" && test "$(find "flow/$d/cells" -name '*.json' | wc -l)" -eq "$n"; do sleep 15; done
      bash flow_worker.sh cpu flow_eval.py finish "$d"
    done
    ;;
esac
