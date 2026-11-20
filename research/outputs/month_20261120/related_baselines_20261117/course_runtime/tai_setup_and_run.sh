#!/usr/bin/env bash
set -euo pipefail
cd /mnt/data/kaigeliang/hiad_course_20261117
while kill -0 477942 2>/dev/null || kill -0 482265 2>/dev/null; do sleep 30; done
export PYTHONPATH="$PWD/extra_site:$PWD/compat_site"
export TORCH_HOME="$PWD/weights/torch-hub"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python - <<'PY'
import hashlib,json,torch,torchvision,faiss,cv2,numpy,hiad
from pathlib import Path
r=Path.cwd(); assert torch.__version__.startswith('2.5.1') and torchvision.__version__.startswith('0.20.1') and torch.cuda.is_available();assert hasattr(faiss,'StandardGpuResources');assert json.loads((r/'input_audit.json').read_text())['status']=='PASS';assert hashlib.sha256((r/'weights/torch-hub/checkpoints/wide_resnet50_2-95faca4d.pth').read_bytes()).hexdigest()=='95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8';assert hashlib.sha256((r/'compat_site/hiad/detectors/hr_patchcore.py').read_bytes()).hexdigest()=='31f35bac5af76608130e194a1ba8d4c2d002a48c0b8b8e45a6b62b537aa51239';assert hashlib.sha256((r/'course_runtime/hiad_candle_normal16_baseline.npz').read_bytes()).hexdigest()=='a9f0fa9d013d60eeaf0633e2207242dd0e3988b11a242c7e1f8118c07327194a';print('TAI_ENV_CHECK_PASS',torch.__version__,torchvision.__version__,numpy.__version__,faiss.__version__,flush=True)
PY
.venv/bin/python -u course_runtime/check_hiad_tai.py > logs/parity-inference.log 2>&1
.venv/bin/python -u course_runtime/check_hiad_tai_train.py > logs/parity-train.log 2>&1
.venv/bin/python - <<'PY'
import json
from pathlib import Path
for p in ['course_runtime/hiad_tai_parity/result.json','course_runtime/hiad_tai_train_parity/result.json']:
 d=json.loads(Path(p).read_text());assert d['all_scores_close_1e-5'] and d['all_maps_close_1e-5'],(p,d['max_abs_score_error'],d['max_abs_map_error']);print('TAI_PARITY_PASS',p,d['max_abs_score_error'],d['max_abs_map_error'],flush=True)
PY
for gpu in 0 1 2 3; do
 tmux new-session -d -s "cv_hiad_tai_gpu${gpu}" "cd /mnt/data/kaigeliang/hiad_course_20261117 && export PYTHONPATH=\$PWD/extra_site:\$PWD/compat_site TORCH_HOME=\$PWD/weights/torch-hub OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; .venv/bin/python -u course_runtime/hiad_tai_runner.py $gpu > logs/hiad-gpu${gpu}.log 2>&1"
 echo "TAI_HIAD_SHARD_STARTED $gpu"
 sleep 10
done
tmux new-session -d -s cv_hiad_tai_evaluate "cd /mnt/data/kaigeliang/hiad_course_20261117 && bash course_runtime/tai_wait_evaluate.sh > logs/hiad-evaluate.log 2>&1"
echo TAI_HIAD_EVALUATOR_WAITING
