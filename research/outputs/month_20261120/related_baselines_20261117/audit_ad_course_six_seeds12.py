"""Normal-only official AnomalyDINO parity audit: 6 classes, 4 K, seed 0.

Run on kliang-server; author detection entry, fixed course references, CPU
FAISS. The query is the first course calibration image, never a test image.
An isolated temporary dataset is discarded after the comparisons.
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('XFORMERS_DISABLED', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import cv2
import faiss
import numpy as np
import torch

home = Path.home()
base = home / 'projects/aiaa3201'
root = home / 'projects/related_baselines_setup_20261117/course_runtime'
source = home / 'runs/visa12_shot_comparison_20261116/source/assets/rgb'
sys.path[:0] = [str(base / 'scripts/p1'), str(base / 'third_party/AnomalyDINO'),
                str(base / 'third_party/dinov2')]
from run_diagnostic import load_frozen_model
from src.detection import run_anomaly_detection

manifest_path = root / 'course_manifest.json'
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == 'b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
m = json.loads(manifest_path.read_text())
torch.set_num_threads(2)
cv2.setNumThreads(1)
faiss.omp_set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.cuda.set_per_process_memory_fraction(.10)
torch.manual_seed(17)
model = load_frozen_model('cuda:0', {'smaller_edge': 448})
dest = root / 'official_ad_course6_seeds12_parity.json'
if dest.exists():
    raise RuntimeError(f'Refusing to overwrite {dest}')
records = []
with tempfile.TemporaryDirectory(prefix='ad-course6-audit-') as temp:
    temp = Path(temp)
    for cls in ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum'):
        for seed in (1, 2):
            k = 4
            cell = m['classes'][cls]['seeds'][str(seed)][str(k)]
            refs, im = cell['references'], cell['calibration'][0]
            isolated = temp / f'{cls}-s{seed}-k{k}'
            train = isolated / cls / 'train/good'
            good = isolated / cls / 'test/good'
            train.mkdir(parents=True)
            good.mkdir(parents=True)
            for i, ref in enumerate(refs):
                (train / f'{i:02d}.jpg').symlink_to(source / ref)
            (good / '00.jpg').symlink_to(source / im)
            np.random.seed(0)
            scores, _, _ = run_anomaly_detection(
                model, cls, data_root=str(isolated), n_ref_samples=-1,
                object_anomalies={cls: []}, plots_dir=str(isolated / 'out'),
                save_examples=False, knn_metric='L2_normalized', knn_neighbors=1,
                faiss_on_cpu=True, masking=True, mask_ref_images=False,
                rotation=True, seed=0, save_patch_dists=True, save_tiffs=False)
            path = root / 'anomalydino_native' / cls / (hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz')
            with np.load(path, allow_pickle=False) as z:
                saved = z['native'][seed, (1, 2, 4, 8).index(k)]
                saved_score = float(z['scores'][seed, (1, 2, 4, 8).index(k)])
            official = np.load(isolated / 'out/anomaly_maps/seed=0' / cls / 'test/good/00.npy')
            assert official.shape == saved.shape
            score = float(scores['good/00.jpg'])
            record = {'class': cls, 'k': k, 'seed': seed, 'image': im, 'references': refs,
                      'grid_abs_max': float(np.max(np.abs(official - saved))),
                      'score_abs': abs(score-saved_score),
                      'nonzero_mismatch': int(np.count_nonzero((official != 0) != (saved != 0)))}
            record['pass'] = record['grid_abs_max'] <= 2e-5 and record['score_abs'] <= 2e-5 and record['nonzero_mismatch'] == 0
            records.append(record)
            print('AUDIT_CELL', json.dumps(record), flush=True)
report = {'status': 'PASS' if len(records) == 12 and all(r['pass'] for r in records) else 'REVIEW',
          'scope': 'six course classes, K4 seeds1/2, first normal calibration query; official entry with one NumPy RNG stream per cell; no test images or labels',
          'tolerance': {'grid_abs_max': 2e-5, 'score_abs': 2e-5, 'nonzero_mismatch': 0},
          'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
          'gpu': torch.cuda.get_device_name(0), 'faiss': 'CPU exact 1NN', 'records': records,
          'limitation': 'Single normal query per class/seed; K1/2/8 for seeds1/2 and test queries were not replayed.'}
dest.write_text(json.dumps(report, indent=2)+'\n')
print('AUDIT_COMPLETE', json.dumps(report), flush=True)
