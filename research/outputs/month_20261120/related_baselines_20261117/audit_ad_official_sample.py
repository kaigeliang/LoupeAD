"""Small official AnomalyDINO parity probe on normal calibration images only.

Runs the unmodified author detection entry point on a temporary symlinked data
tree with exactly the frozen course reference IDs. No test images, labels or
existing result files are modified. GPU encoder; CPU FAISS; K4 seed0; 3 classes.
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

m = json.loads((root / 'course_manifest.json').read_text())
torch.set_num_threads(2)
cv2.setNumThreads(1)
faiss.omp_set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.cuda.set_per_process_memory_fraction(.10)
torch.manual_seed(17)
model = load_frozen_model('cuda:0', {'smaller_edge': 448})
results = []
with tempfile.TemporaryDirectory(prefix='ad-official-audit-') as tmp:
    tmp = Path(tmp)
    for cls in ('candle', 'capsules', 'cashew'):
        cell = m['classes'][cls]['seeds']['0']['4']
        refs, queries = cell['references'], cell['calibration'][:2]
        train = tmp / cls / 'train/good'
        good = tmp / cls / 'test/good'
        train.mkdir(parents=True)
        good.mkdir(parents=True)
        for i, im in enumerate(refs):
            (train / f'{i:02d}.jpg').symlink_to(source / im)
        for i, im in enumerate(queries):
            (good / f'{i:02d}.jpg').symlink_to(source / im)
        # A reproducible single stream, as opposed to resetting PCA before each
        # query as the course producer does. This samples one official stream.
        np.random.seed(0)
        scores, _, _ = run_anomaly_detection(
            model, cls, data_root=str(tmp), n_ref_samples=-1,
            object_anomalies={cls: []}, plots_dir=str(tmp / 'out'),
            save_examples=False, knn_metric='L2_normalized', knn_neighbors=1,
            faiss_on_cpu=True, masking=True, mask_ref_images=False,
            rotation=True, seed=0, save_patch_dists=True, save_tiffs=False)
        for i, im in enumerate(queries):
            key = hashlib.sha256(im.encode()).hexdigest()[:20] + '.npz'
            with np.load(root / 'anomalydino_native' / cls / key, allow_pickle=False) as z:
                saved_grid = z['native'][0, 2]
                saved_score = float(z['scores'][0, 2])
            official = np.load(tmp / 'out/anomaly_maps/seed=0' / cls / f'test/good/{i:02d}.npy')
            assert official.shape == saved_grid.shape
            score = float(scores[f'good/{i:02d}.jpg'])
            results.append({'class': cls, 'query': im, 'references': refs,
                            'official_score': score, 'saved_score': saved_score,
                            'score_abs_diff': abs(score-saved_score),
                            'grid_max_abs_diff': float(np.max(np.abs(official-saved_grid))),
                            'grid_nonzero_mismatch_count': int(np.count_nonzero((official != 0) != (saved_grid != 0)))})
        print('CHECKED', cls, flush=True)
report = {'scope': 'author detection entry point, 3 classes x K4 seed0 x 2 normal calibration queries; reference IDs fixed; one NumPy RNG stream initialized at 0',
          'gpu': torch.cuda.get_device_name(0), 'faiss': 'CPU exact 1NN',
          'not_proven': 'full matrix parity, other RNG streams, test images, or end-to-end course compliance',
          'results': results}
Path('/tmp/ad_official_sample_audit_20261117.json').write_text(json.dumps(report, indent=2) + '\n')
print('AUDIT_COMPLETE', json.dumps(report), flush=True)
