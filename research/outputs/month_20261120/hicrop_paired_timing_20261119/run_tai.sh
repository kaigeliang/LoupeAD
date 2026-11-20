#!/usr/bin/env bash
set -euo pipefail
cd /mnt/data/kaigeliang/hicrop_paired_timing_20261119
dep=/mnt/data/kaigeliang/hiad_course_20261117
dev=GPU-e22b1366-7f4d-0649-9f1e-851b1e48a672
export CUDA_VISIBLE_DEVICES="$dev" PYTHONPATH="$dep/extra_site:$dep/compat_site"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
test ! -f timing_raw.json
nvidia-smi -i "$dev" --query-gpu=index,name,uuid,driver_version,pci.bus_id,pstate,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu --format=csv > gpu_before.csv
nvidia-smi pmon -i "$dev" -d 1 -c 8 -s u -o DT > preflight_pmon.log
"$dep/.venv/bin/python" - <<'PY'
from pathlib import Path
from statistics import median
rows=[s.split() for s in Path("preflight_pmon.log").read_text().splitlines() if not s.startswith("#")]
samples={}
for s in rows:
    if len(s)>5 and s[4] in ("C","C+G") and s[5].isdigit():
        samples.setdefault(tuple(s[:2]),0)
        samples[tuple(s[:2])] += int(s[5])
assert not samples or (median(samples.values())<15 and max(samples.values())<=25),samples
PY
nvidia-smi pmon -i "$dev" -d 1 -s u -o DT > pmon.log &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
date -Is
for phase in smoke timing; do
    taskset -c 32,33 "$dep/.venv/bin/python" -u benchmark.py "$phase" --gpu "$dev"
done
nvidia-smi -i "$dev" --query-gpu=index,name,uuid,driver_version,pci.bus_id,pstate,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu --format=csv > gpu_after.csv
date -Is
