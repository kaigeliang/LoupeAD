"""Frozen first-pass rotation-reference diagnostic with size-matched controls.

This is a development-only diagnostic, not a method proposal or confirmation run.
It preserves the P1 scoring path and queries while adding deterministic identity
duplication and one-random-angle-per-reference controls.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection

CONTROL_ARMS = ('A0_rotation', 'A1_no_rotation', 'A2_duplicate_identity',
                'A3_random_single_rotation', 'A4_random_token_compression')
ROTATION_ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)


def verify_transferred_pins():
    """Verify every pinned source file on the isolated runner copy.

    The source checkout commits are verified locally before transfer; Git metadata
    is intentionally not copied into the run tree. Every used third-party file
    and every preparation instrumentation file is rechecked by SHA-256 here.
    """
    pins = json.loads((OUT / 'asset_pins.json').read_text())
    for item in pins['code']:
        for name, expected in item['used_file_sha256'].items():
            path = ROOT / item['local_path'] / name
            if sha256(path) != expected:
                raise ValueError(f'Pinned source file mismatch: {item["repo"]}:{name}')
    for key in ('checkpoint', 'split_csv', 'config'):
        item = pins[key]
        if sha256(ROOT / item['local_path']) != item['sha256']:
            raise ValueError(f'Pinned asset mismatch: {key}')
    for name, expected in pins.get('instrumentation_sha256', {}).items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'Pinned instrumentation mismatch: {name}')
    return pins


def nearest_gpu(bank_tensor, bank_norm2, query, query_norm2, torch):
    """Exact float32 normalized-L2/2 search with the bank resident on CUDA."""
    similarity = torch.mm(query, bank_tensor.T)
    d2 = query_norm2 + bank_norm2.unsqueeze(0) - 2.0 * similarity
    distances, indices = torch.min(torch.clamp_min(d2, 0.0), dim=1)
    return (distances * 0.5).cpu().numpy(), indices.cpu().numpy()


def decode_random_matches(indices, catalog):
    """Decode random-token bank indices through exact source angle and token IDs."""
    import cv2
    import numpy as np
    tokens, sources = catalog['tokens'], catalog['sources']
    selected = [tokens[int(i)] for i in indices]
    group_ids = np.asarray([x[0] for x in selected], dtype=np.int32)
    patch_ids = np.asarray([x[1] for x in selected], dtype=np.int32)
    rows, cols = np.empty(len(indices), np.int32), np.empty(len(indices), np.int32)
    angles = np.empty(len(indices), np.int16)
    centers = np.empty((len(indices), 2), np.float32)
    outside = np.empty(len(indices), bool)
    references = np.empty(len(indices), dtype='<U512')
    for group_id in np.unique(group_ids):
        select = group_ids == group_id
        source = sources[int(group_id)]
        gh, gw = source['geometry']['grid_hw']
        rh, rw = source['geometry']['resized_hw']
        ow, oh = source['geometry']['original_wh']
        local = patch_ids[select]
        yy, xx = local // gw, local % gw
        rows[select], cols[select], angles[select] = yy, xx, source['angle']
        references[select] = source['reference_image']
        rotated_xy = np.column_stack(((xx + .5) * 14 * ow / rw - .5,
                                      (yy + .5) * 14 * oh / rh - .5,
                                      np.ones(len(xx))))
        inverse = cv2.invertAffineTransform(np.asarray(source['geometry']['affine_original_to_rotated']))
        xy = rotated_xy @ inverse.T
        centers[select] = xy
        outside[select] = ((xy[:, 0] < 0) | (xy[:, 0] > ow-1) |
                           (xy[:, 1] < 0) | (xy[:, 1] > oh-1))
    return dict(source_block_id=group_ids, source_reference_image=references,
                source_angle_degrees=angles, source_patch_row=rows, source_patch_col=cols,
                source_original_center_xy=centers, source_center_outside_original=outside)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--execute-gpu', action='store_true')
    parser.add_argument('--user-authorization-message', default='')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'research/outputs/rotref_minimal_v1/protocol.json')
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


def execute(args, selection, pins, config, protocol):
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
    torch.set_num_threads(2)
    model = load_frozen_model(args.device, config)
    from src.utils import rotate_image
    from torchvision.transforms import functional as TF
    faiss.omp_set_num_threads(4)
    count = 0
    save_json(output / 'run_config.json', dict(config=config, pins=pins,
              selection_sha256=sha256(OUT / 'selection_manifest.json'),
              protocol_sha256=sha256(args.protocol),
              protocol_version=protocol['schema'],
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
    parity_checks = []
    sample_labels = {r['image']: r['label'] for r in selection['samples'] if r['role'] == 'development_query'}
    try:
        for cls in config['classes']:
            spec = selection['classes'][cls]
            ref_ids = sorted({p for d in spec['references'].values() for paths in d.values() for p in paths})
            cache = {(p, a): extract(p, a) for p in ref_ids for a in config['arms']['A0_rotation']}
            bank_cache, bank_cpu_cache, catalog_cache = {}, {}, {}
            for seed in config['reference_seeds']:
                for k in config['shots']:
                    for arm in CONTROL_ARMS:
                        banks = []
                        references = spec['references'][str(seed)][str(k)]
                        if arm == 'A4_random_token_compression':
                            sources, tokens = [], []
                            for ref in references:
                                source_index = len(sources)
                                angle_group = []
                                for angle in ROTATION_ANGLES:
                                    feat, ref_geo = cache[(ref, angle)]
                                    sources.append(dict(reference_image=ref, angle=angle, geometry=ref_geo))
                                    angle_group.append(feat)
                                pool = np.concatenate(angle_group, axis=0)
                                digest = __import__('hashlib').sha256(
                                    f"rotref-minimal-v1.2|{cls}|{seed}|{k}|{ref}".encode()).hexdigest()
                                rng = np.random.default_rng(int(digest[:16], 16))
                                per_reference = len(angle_group[0])
                                chosen = np.sort(rng.choice(len(pool), size=per_reference, replace=False))
                                banks.append(pool[chosen])
                                tokens.extend([[source_index + int(ix) // per_reference,
                                                int(ix) % per_reference] for ix in chosen])
                            blocks = dict(sources=sources, tokens=tokens)
                        else:
                            blocks, offset = [], 0
                            for ref in references:
                                if arm == 'A0_rotation':
                                    angles = ROTATION_ANGLES
                                elif arm == 'A1_no_rotation':
                                    angles = (0,)
                                elif arm == 'A2_duplicate_identity':
                                    angles = (0,) * len(ROTATION_ANGLES)
                                else:
                                    key = f"rotref-minimal-v1|{cls}|{seed}|{k}|{ref}".encode()
                                    angle_index = int(__import__('hashlib').sha256(key).hexdigest()[:16], 16) % len(ROTATION_ANGLES)
                                    angles = (ROTATION_ANGLES[angle_index],)
                                for angle in angles:
                                    feat, ref_geo = cache[(ref, angle)]
                                    banks.append(feat)
                                    blocks.append(dict(offset=offset, count=len(feat), reference_image=ref,
                                                       angle=angle, geometry=ref_geo, arm=arm))
                                    offset += len(feat)
                        bank_cpu = normalize_features(np.concatenate(banks))
                        expected_rows_per_reference = len(cache[(references[0], 0)][0])
                        expected_rows = len(references) * expected_rows_per_reference
                        if arm in ('A0_rotation', 'A2_duplicate_identity'):
                            expected_rows *= len(ROTATION_ANGLES)
                        if len(bank_cpu) != expected_rows:
                            raise ValueError(f'BANK_CARDINALITY_FAIL:{cls}:{seed}:{k}:{arm}:{len(bank_cpu)}!={expected_rows}')
                        bank_tensor = torch.from_numpy(bank_cpu).to(device=args.device)
                        bank_norm2 = torch.sum(bank_tensor * bank_tensor, dim=1)
                        key = (seed, k, arm)
                        bank_cpu_cache[key] = bank_cpu
                        bank_cache[key] = (bank_tensor, bank_norm2)
                        catalog_cache[key] = blocks
            query_ids = spec['queries']['normal'] + spec['queries']['anomaly']
            processed = 0
            parity_done = False
            # GT is not read until AFTER all scoring for this class.
            for path in query_ids + spec['calibration']:
                features, geo = extract(path, 0)
                np.random.seed(config['pca_random_state'])
                mask = model.compute_background_mask(features, tuple(geo['grid_hw']), threshold=10, masking_type=True)
                q = normalize_features(features)
                query_hash = __import__('hashlib').sha256(path.encode()).hexdigest()[:16]
                query_tensor = torch.from_numpy(q).to(device=args.device)
                query_norm2 = torch.sum(query_tensor * query_tensor, dim=1, keepdim=True)
                for seed in config['reference_seeds']:
                    for k in config['shots']:
                        run_id = f'{cls}/seed{seed}/k{k}'
                        pair_dist = {}
                        for arm in CONTROL_ARMS:
                            key = (seed, k, arm)
                            bank_tensor, bank_norm2 = bank_cache[key]
                            d, idx = nearest_gpu(bank_tensor, bank_norm2, query_tensor, query_norm2, torch)
                            pair_dist[arm] = d
                            score = official_image_score(d, mask)
                            role = 'calibration' if path in spec['calibration'] else 'development_query'
                            scores.append(dict(image=path, class_name=cls, role=role, seed=seed, k=k, arm=arm, score=score))
                            if not parity_done and path == query_ids[0] and arm != 'A2_duplicate_identity':
                                cpu_d, cpu_i = nearest(bank_cpu_cache[key], q)
                                parity_checks.append(dict(class_name=cls, seed=seed, k=k, arm=arm,
                                    max_abs_distance_error=float(np.max(np.abs(cpu_d-d))),
                                    mean_abs_distance_error=float(np.mean(np.abs(cpu_d-d))),
                                    nearest_index_disagreements=int(np.sum(cpu_i != idx)),
                                    cells=int(len(d))))
                                if np.max(np.abs(cpu_d-d)) > 2e-5:
                                    raise ValueError(f'GPU_FAISS_PARITY_FAIL:{cls}:{seed}:{k}:{arm}')
                            if role == 'development_query' and sample_labels[path] == 'anomaly':
                                folder = output / run_id / arm
                                folder.mkdir(parents=True, exist_ok=True)
                                catalog = folder / 'bank_catalog.json'
                                if not catalog.exists():
                                    save_json(catalog, catalog_cache[key])
                                provenance = (decode_random_matches(idx, catalog_cache[key])
                                              if arm == 'A4_random_token_compression'
                                              else decode_matches(idx, catalog_cache[key]))
                                np.savez_compressed(folder / f'{query_hash}.npz',
                                                    raw_pre_mask_distance=d, nearest_bank_index=idx,
                                                    query_keep_mask=mask,
                                                    **provenance)
                        if path in query_ids and sample_labels[path] == 'anomaly':
                            folder = output / run_id / 'paired'
                            folder.mkdir(parents=True, exist_ok=True)
                            delta = pair_dist['A1_no_rotation'] - pair_dist['A0_rotation']
                            if delta.min() < -2e-5:
                                raise ValueError('Bank-containment distance check failed; inspect scoring')
                            np.savez_compressed(folder / f'{query_hash}.npz', delta_no_rotation_minus_augmented=delta,
                                                strict_distance_reduction=delta > 2e-5)
                        duplicate_error = float(np.max(np.abs(pair_dist['A2_duplicate_identity'] - pair_dist['A1_no_rotation'])))
                        if duplicate_error > 2e-5:
                            raise ValueError(f'DUPLICATE_IDENTITY_CONTROL_FAIL:{cls}:{seed}:{k}:{duplicate_error}')
                parity_done = parity_done or (path == query_ids[0])
                processed += 1
                if processed % 16 == 0:
                    print(f'PROGRESS class={cls} inputs={processed}/{len(query_ids)+len(spec["calibration"])} '
                          f'forwards={count} seconds={time.monotonic()-start:.1f}', flush=True)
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
        save_json(output / 'gpu_faiss_distance_parity.json', dict(status='PASS' if parity_checks and max(x['max_abs_distance_error'] for x in parity_checks) <= 2e-5 else 'FAIL',
                  tolerance=2e-5, checked_rows=len(parity_checks), checks=parity_checks))
        save_json(output / 'completion.json', dict(status='STAGE1_CONTROL_SCORES_AND_TRACES_WRITTEN_NOT_YET_INTERPRETED',
                  forward_images=count, elapsed_seconds=time.monotonic()-start, training_updates=0,
                  control_arms=list(CONTROL_ARMS), gpu_faiss_parity_checks=len(parity_checks),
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
    pins = verify_transferred_pins()
    selection = verify_selection()
    config = json.loads(CONFIG.read_text())
    protocol = json.loads(args.protocol.read_text())
    if protocol.get('schema') != 'rotref-minimal-v1.2' or protocol.get('status') != 'FROZEN_READY_TO_RUN':
        raise SystemExit('ROTREF_PROTOCOL_NOT_FROZEN')
    if protocol['source']['runner_sha256'] != sha256(__file__):
        raise SystemExit('ROTREF_RUNNER_HASH_MISMATCH')
    if args.preflight:
        print(json.dumps(dict(status='FROZEN_READY_TO_RUN', model_forward_called=False,
                              selected_samples=len(selection['samples']), config_sha256=sha256(CONFIG),
                              protocol_sha256=sha256(args.protocol)), indent=2))
        return
    execute(args, selection, pins, config, protocol)


if __name__ == '__main__':
    main()
