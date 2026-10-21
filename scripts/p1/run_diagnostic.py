"""Prepared baseline instrumentation. Execution REQUIRES a later explicit user GPU command.

--preflight is CPU-only and performs no learned model forward pass.
This file does not implement a new anomaly detector, selector, or adaptive gate.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from common import ROOT, OUT, CONFIG, require_pins, save_json, sha256, verify_selection


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--execute-gpu', action='store_true')
    parser.add_argument('--user-authorization-message', default='')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    return parser.parse_args()


def load_frozen_model(device, config):
    import torch
    sys.path.insert(0, str(ROOT / 'third_party/dinov2'))
    sys.path.insert(0, str(ROOT / 'third_party/AnomalyDINO'))
    from dinov2.hub.backbones import dinov2_vits14
    from src.backbones import DINOv2Wrapper
    from torchvision import transforms

    class LocalDINO(DINOv2Wrapper):
        def load_model(self):
            model = dinov2_vits14(pretrained=False)
            state = torch.load(ROOT / 'weights/dinov2_vits14_pretrain.pth', map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval().requires_grad_(False)
            self.transform = transforms.Compose([
                transforms.Resize(self.smaller_edge_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                transforms.ToTensor(),
                transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
            ])
            return model.to(self.device)

    return LocalDINO('dinov2_vits14', device, smaller_edge_size=config['smaller_edge'])


def execute(args, selection, pins, config):
    # Heavy imports and all CUDA calls are BELOW the explicit execution gate.
    import cv2
    import faiss
    import numpy as np
    import torch
    from trace_core import normalize_features, nearest, official_image_score, geometry, decode_matches, query_mask_occupancy
    if not args.device.startswith('cuda:') or not torch.cuda.is_available():
        raise RuntimeError('GPU run requires explicitly selected available CUDA device; no CPU/MPS inference fallback')
    if not args.output:
        raise ValueError('--output must name a new directory below runs/')
    output = args.output.resolve()
    if ROOT / 'runs' not in output.parents or output.exists():
        raise ValueError('Output must be a NEW directory below this repository runs/')
    output.mkdir(parents=True)
    start = time.monotonic()
    os.environ['XFORMERS_DISABLED'] = '1'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_frozen_model(args.device, config)
    from src.utils import rotate_image, dists2map
    from torchvision.transforms import functional as TF
    faiss.omp_set_num_threads(4)
    count = 0
    save_json(output / 'run_config.json', dict(config=config, pins=pins,
              selection_sha256=sha256(OUT / 'selection_manifest.json'),
              authorization=args.user_authorization_message, device=args.device,
              gpu_name=torch.cuda.get_device_name(torch.device(args.device)),
              status='RUNNING', training_updates=0))

    def extract(path, angle):
        nonlocal count
        if count >= config['max_gpu_forward_images'] or time.monotonic()-start > config['gpu_wallclock_cap_seconds']:
            raise RuntimeError('Predeclared pilot forward/wallclock budget reached; no automatic restart')
        rgb = cv2.cvtColor(cv2.imread(str(ROOT / 'data/visa_p1/raw' / path)), cv2.COLOR_BGR2RGB)
        transformed = rotate_image(rgb, angle) if angle else rgb
        tensor, grid = model.prepare_image(transformed)
        # Same transform geometry as official wrapper; used only for trace coordinate mapping.
        from PIL import Image
        resized = model.transform.transforms[0](Image.fromarray(transformed))
        resized_hw = (resized.height, resized.width)
        feat = model.extract_features(tensor)
        count += 1
        return feat, geometry((rgb.shape[1], rgb.shape[0]), resized_hw, grid, angle)

    scores = []
    try:
        for cls in config['classes']:
            spec = selection['classes'][cls]
            ref_ids = sorted({p for d in spec['references'].values() for paths in d.values() for p in paths})
            cache = {(p, a): extract(p, a) for p in ref_ids for a in config['arms']['A0_rotation']}
            query_ids = spec['queries']['normal'] + spec['queries']['anomaly']
            # GT is not read until AFTER all scoring for this class.
            for path in query_ids + spec['calibration']:
                features, geo = extract(path, 0)
                np.random.seed(config['pca_random_state'])
                mask = model.compute_background_mask(features, tuple(geo['grid_hw']), threshold=10, masking_type=True)
                q = normalize_features(features)
                query_hash = __import__('hashlib').sha256(path.encode()).hexdigest()[:16]
                for seed in config['reference_seeds']:
                    for k in config['shots']:
                        run_id = f'{cls}/seed{seed}/k{k}'
                        pair_dist = {}
                        for arm, angles in config['arms'].items():
                            banks, blocks = [], []
                            offset = 0
                            for ref in spec['references'][str(seed)][str(k)]:
                                for angle in angles:
                                    feat, ref_geo = cache[(ref, angle)]
                                    banks.append(feat)
                                    blocks.append(dict(offset=offset, count=len(feat), reference_image=ref,
                                                       angle=angle, geometry=ref_geo))
                                    offset += len(feat)
                            bank = normalize_features(np.concatenate(banks))
                            d, idx = nearest(bank, q)
                            pair_dist[arm] = d
                            score = official_image_score(d, mask)
                            role = 'calibration' if path in spec['calibration'] else 'development_query'
                            scores.append(dict(image=path, class_name=cls, role=role, seed=seed, k=k, arm=arm, score=score))
                            if role == 'development_query':
                                folder = output / run_id / arm
                                folder.mkdir(parents=True, exist_ok=True)
                                catalog = folder / 'bank_catalog.json'
                                if not catalog.exists():
                                    save_json(catalog, blocks)
                                native = np.where(mask, d, 0).reshape(geo['grid_hw'])
                                provenance = decode_matches(idx, blocks)
                                post = dists2map(native, (geo['original_wh'][1], geo['original_wh'][0], 3))
                                np.savez_compressed(folder / f'{query_hash}.npz',
                                                    raw_pre_mask_distance=d, nearest_bank_index=idx,
                                                    query_keep_mask=mask, native_grid=native, post_map=post,
                                                    **provenance)
                        if path in query_ids:
                            folder = output / run_id / 'paired'
                            folder.mkdir(parents=True, exist_ok=True)
                            delta = pair_dist['A1_no_rotation'] - pair_dist['A0_rotation']
                            if delta.min() < -2e-5:
                                raise ValueError('Bank-containment distance check failed; inspect scoring')
                            np.savez_compressed(folder / f'{query_hash}.npz', delta_no_rotation_minus_augmented=delta,
                                                strict_distance_reduction=delta > 2e-5)
                save_json(output / f'query_{query_hash}.json', dict(image=path, geometry=geo))
            # Analysis-only GT join. It cannot change bank, mask, threshold, or selected IDs.
            for row in selection['samples']:
                if row['class_name'] == cls and row['role'] == 'development_query' and row['mask']:
                    query_hash = __import__('hashlib').sha256(row['image'].encode()).hexdigest()[:16]
                    meta = json.loads((output / f'query_{query_hash}.json').read_text())
                    mask = cv2.imread(str(ROOT / 'data/visa_p1/raw' / row['mask']), cv2.IMREAD_GRAYSCALE)
                    occ = query_mask_occupancy(mask, meta['geometry']['resized_hw'], meta['geometry']['grid_hw'])
                    np.savez_compressed(output / f'gt_analysis_{query_hash}.npz', gt_cell_occupancy=occ)
        save_json(output / 'scores.json', scores)
        save_json(output / 'completion.json', dict(status='SCORES_AND_TRACES_WRITTEN_NOT_YET_INTERPRETED',
                  forward_images=count, elapsed_seconds=time.monotonic()-start, training_updates=0,
                  note='Metrics and go/no-go require separate analysis; no automatic algorithm search'))
    except Exception as error:
        save_json(output / 'partial_scores.json', scores)
        save_json(output / 'failure.json', dict(status='FAILED_OR_BUDGET_STOP', error=str(error), forward_images=count,
                                              elapsed_seconds=time.monotonic()-start, automatic_retry=False))
        raise


def main():
    args = parse_args()
    if not args.preflight and (not args.execute_gpu or not args.user_authorization_message.strip()):
        raise SystemExit('WAIT_FOR_USER_GPU_COMMAND: preparation does not authorize inference. Use --preflight for CPU checks.')
    if args.preflight and args.execute_gpu:
        raise SystemExit('Choose CPU preflight OR explicitly authorized GPU execution')
    pins = require_pins()
    selection = verify_selection()
    config = json.loads(CONFIG.read_text())
    if args.preflight:
        print(json.dumps(dict(status='PREPARED_WAIT_FOR_USER_GPU_COMMAND', model_forward_called=False,
                              selected_samples=len(selection['samples']), config_sha256=sha256(CONFIG)), indent=2))
        return
    execute(args, selection, pins, config)


if __name__ == '__main__':
    main()
