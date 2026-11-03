"""Frozen development-only DINOv2 depth comparison; no training or tuning."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ARMS = {'L6': 5, 'L12': 11}
ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
PROTOCOL = ROOT / 'research/outputs/depth_screen_v1/protocol.json'


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--execute-gpu', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['status'] != 'FROZEN_READY_TO_RUN' or protocol['runner_sha256'] != sha256(__file__):
        raise SystemExit('PROTOCOL_OR_RUNNER_MISMATCH')
    for name, expected in protocol['input_sha256'].items():
        if sha256(ROOT / name) != expected:
            raise SystemExit(f'INPUT_HASH_MISMATCH:{name}')
    pins = verify_transferred_pins()
    selection = verify_selection()
    config = json.loads(CONFIG.read_text())
    if args.preflight:
        print(json.dumps({'status': 'PASS', 'forwards': 0, 'samples': len(selection['samples']),
                          'protocol_sha256': sha256(PROTOCOL)}, indent=2))
        return
    if not args.output or ROOT / 'runs' not in args.output.resolve().parents or args.output.exists():
        raise SystemExit('A NEW output directory below runs/ is required')
    output = args.output.resolve()
    output.mkdir(parents=True)
    os.environ['XFORMERS_DISABLED'] = '1'
    import cv2
    import faiss
    import numpy as np
    import torch
    from PIL import Image
    from trace_core import normalize_features, nearest, official_image_score, geometry, query_mask_occupancy
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(4)
    start = time.monotonic()
    count = 0
    scores, parity, features_parity = [], [], []
    model = load_frozen_model('cuda:0', config)
    from src.utils import rotate_image
    save_json(output / 'run_config.json', {'protocol_sha256': sha256(PROTOCOL),
              'selection_sha256': sha256(OUT / 'selection_manifest.json'), 'config': config,
              'gpu_name': torch.cuda.get_device_name(0), 'training_updates': 0})

    def extract(path, angle, check=False):
        nonlocal count
        needed = 2 if check else 1
        if count + needed > protocol['max_forwards'] or time.monotonic() - start > protocol['wall_seconds_cap']:
            raise RuntimeError('FROZEN_BUDGET_REACHED')
        bgr = cv2.imread(str(ROOT / 'data/visa_p1/raw' / path))
        if bgr is None:
            raise ValueError(f'IMAGE_READ_FAIL:{path}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = rotate_image(rgb, angle) if angle else rgb
        tensor, grid = model.prepare_image(image)
        resized = model.transform.transforms[0](Image.fromarray(image))
        with torch.inference_mode():
            layers = model.model.get_intermediate_layers(tensor.unsqueeze(0).to('cuda:0'), n=[5, 11], norm=True)
        count += 1
        features = {name: layers[i].squeeze(0).cpu().numpy() for i, name in enumerate(ARMS)}
        if check:
            expected = model.extract_features(tensor)
            count += 1
            err = float(np.max(np.abs(features['L12'] - expected)))
            features_parity.append({'image': path, 'max_abs': err})
            if err > protocol['feature_parity_abs_tolerance']:
                raise RuntimeError('L12_OFFICIAL_FEATURE_PARITY_FAIL')
        geo = geometry((rgb.shape[1], rgb.shape[0]), (resized.height, resized.width), grid, angle)
        return features, geo

    try:
        for cls in config['classes']:
            spec = selection['classes'][cls]
            refs = sorted({p for choices in spec['references'].values() for paths in choices.values() for p in paths})
            cache = {(p, a): extract(p, a) for p in refs for a in ANGLES}
            banks = {}
            for seed in config['reference_seeds']:
                for k in config['shots']:
                    refset = spec['references'][str(seed)][str(k)]
                    for arm in ARMS:
                        bank = normalize_features(np.concatenate([cache[(ref, a)][0][arm] for ref in refset for a in ANGLES]))
                        gpu = torch.from_numpy(bank).to('cuda:0')
                        banks[(seed, k, arm)] = (bank, gpu, torch.sum(gpu * gpu, dim=1))
            queries = spec['queries']['normal'] + spec['queries']['anomaly']
            for pos, path in enumerate(queries + spec['calibration']):
                features, geo = extract(path, 0, check=(pos == 0))
                np.random.seed(config['pca_random_state'])
                keep = model.compute_background_mask(features['L12'], tuple(geo['grid_hw']), threshold=10, masking_type=True)
                qs = {arm: normalize_features(features[arm]) for arm in ARMS}
                qt = {arm: torch.from_numpy(q).to('cuda:0') for arm, q in qs.items()}
                qn = {arm: torch.sum(q * q, dim=1, keepdim=True) for arm, q in qt.items()}
                token = hashlib.sha256(path.encode()).hexdigest()[:16]
                role = 'calibration' if path in spec['calibration'] else 'development_query'
                for seed in config['reference_seeds']:
                    for k in config['shots']:
                        maps = {}
                        for arm in ARMS:
                            cpu, gpu, norms = banks[(seed, k, arm)]
                            d, idx = nearest_gpu(gpu, norms, qt[arm], qn[arm], torch)
                            if pos == 0:
                                ref_d, ref_idx = nearest(cpu, qs[arm])
                                err = float(np.max(np.abs(ref_d - d)))
                                parity.append({'class': cls, 'seed': seed, 'k': k, 'arm': arm,
                                               'max_abs': err, 'index_disagreements': int(np.sum(ref_idx != idx))})
                                if err > protocol['distance_parity_abs_tolerance']:
                                    raise RuntimeError('GPU_FAISS_PARITY_FAIL')
                            scores.append({'image': path, 'class_name': cls, 'seed': seed, 'k': k, 'arm': arm,
                                           'role': role, 'score': official_image_score(d, keep)})
                            maps[arm] = np.where(keep.ravel(), d, 0)
                        if role == 'development_query' and path in spec['queries']['anomaly']:
                            folder = output / cls / f'seed{seed}' / f'k{k}'
                            folder.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(folder / f'{token}.npz', L6=maps['L6'], L12=maps['L12'])
                if role == 'development_query' and path in spec['queries']['anomaly']:
                    save_json(output / f'geometry_{token}.json', geo)
                if (pos + 1) % 16 == 0:
                    print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}', flush=True)
        # Seal all scores before reading any ground-truth mask.
        save_json(output / 'scores.json', scores)
        save_json(output / 'scoring_seal.json', {'scores_sha256': sha256(output / 'scores.json'),
                  'forwards': count, 'gt_masks_read_before_seal': False})
        for row in selection['samples']:
            if row['role'] != 'development_query' or row['label'] != 'anomaly' or not row['mask']:
                continue
            token = hashlib.sha256(row['image'].encode()).hexdigest()[:16]
            geo = json.loads((output / f'geometry_{token}.json').read_text())
            mask = cv2.imread(str(ROOT / 'data/visa_p1/raw' / row['mask']), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError('GT_MASK_READ_FAIL')
            occ = query_mask_occupancy(mask, geo['resized_hw'], geo['grid_hw'])
            np.savez_compressed(output / f'gt_{token}.npz', occupancy=occ)
        save_json(output / 'parity.json', {'feature_checks': features_parity, 'distance_checks': parity})
        save_json(output / 'completion.json', {'status': 'SCORES_AND_GT_ANALYSIS_INPUTS_COMPLETE',
                  'forward_images': count, 'score_rows': len(scores), 'elapsed_seconds': time.monotonic()-start,
                  'feature_checks': len(features_parity), 'distance_checks': len(parity), 'training_updates': 0})
    except Exception as exc:
        save_json(output / 'failure.json', {'status': 'FAILED_OR_BUDGET_STOP', 'error': str(exc),
                  'forward_images': count, 'elapsed_seconds': time.monotonic()-start})
        raise


if __name__ == '__main__':
    main()
