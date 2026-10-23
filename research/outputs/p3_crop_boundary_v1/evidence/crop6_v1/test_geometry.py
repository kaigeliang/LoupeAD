"""CPU-only geometry tests with synthetic RGB/GT and the actual prior producer."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from PIL import Image
import geometry as g


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(prior_path, backbone_path):
    started = time.monotonic()
    cv2.setNumThreads(1)
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    check('normalized_integer_offsets', g.shift_offsets(1001, 1499) == (27, -27))
    check('offset_python_ties_to_even', g.shift_offsets(56, 28) == (2, 0))
    values = np.array([0, 1, 5, 10, 127, 128, 195, 196, 254, 255], dtype=np.uint8)
    rgb = np.broadcast_to(values[None, :, None], (2, len(values), 3)).copy()
    saved = rgb.copy()
    check('brightness_exact_round_clip', np.array_equal(g.stress_rgb(rgb, 'bright_130')[0, :, 0], [0, 1, 6, 13, 165, 166, 254, 255, 255, 255]))
    check('dim_exact_round', np.array_equal(g.stress_rgb(rgb, 'dim_070')[0, :, 0], [0, 1, 4, 7, 89, 90, 136, 137, 178, 178]))
    check('input_not_mutated', np.array_equal(rgb, saved))
    try:
        g.stress_rgb(rgb, 'unfrozen_condition')
    except ValueError:
        check('unknown_condition_rejected', True)
    else:
        raise AssertionError('unknown condition accepted')

    # Independently derive REFLECT_101 gather indices; do not use another warp
    # as the expected RGB result.
    h, w = 117, 173
    yy, xx = np.indices((h, w))
    marker = ((xx < 7) & (yy > h - 9)) | ((xx == 90) & (yy == 50))
    source = np.stack([marker.astype(np.uint8) * 255, (xx % 256).astype(np.uint8), (yy % 256).astype(np.uint8)], axis=-1)
    dx, dy = g.shift_offsets(w, h)
    def reflected(indices, length):
        period = 2 * (length - 1)
        k = indices % period
        return np.where(k < length, k, period - k)
    expected = source[reflected(yy - dy, h), reflected(xx - dx, w)]
    moved = g.stress_rgb(source, 'shift_12_m8')
    check('shift_direction_and_reflect101_independent', np.array_equal(moved, expected))
    transformed_gt = cv2.warpAffine(marker.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101).astype(bool)
    check('synthetic_GT_reflect_alignment', np.array_equal(moved[:, :, 0] > 0, transformed_gt))
    gt448 = np.asarray(Image.fromarray(transformed_gt.astype(np.uint8)).resize((448, 448), Image.Resampling.NEAREST)) > 0
    source_mask448 = np.asarray(Image.fromarray((moved[:, :, 0] > 0).astype(np.uint8)).resize((448, 448), Image.Resampling.NEAREST)) > 0
    check('synthetic_GT_alignment_after_nearest448', np.array_equal(gt448, source_mask448))
    check('reflected_border_positive_is_annotated', bool(transformed_gt[h - 1, 0]))

    prior = module_from(prior_path, 'prior_crop_v1_geometry_test')
    clean_errors = []
    wrong_order_differences = []
    with tempfile.TemporaryDirectory(prefix='crop6_geometry_test_') as temp:
        root = Path(temp)
        folder = root / 'assets/rgb'
        folder.mkdir(parents=True)
        prior.ROOT = root
        for w, h in [(1001, 1499), (1500, 1000), (448, 448)]:
            yy, xx = np.indices((h, w))
            a = np.stack([(17 * xx + 39 * yy) % 256, (xx ^ yy) % 256, (3 * xx + 7 * yy) % 256], axis=-1).astype(np.uint8)
            image = f'synthetic_{w}_{h}.png'
            Image.fromarray(a).save(folder / image)
            current = g.load_views(root, image, 'clean')
            previous = prior.load_views(image)
            arrays_new = [current[0], *current[1], *current[2]]
            arrays_old = [previous[0], *previous[1], *previous[2]]
            clean_errors.append(max(int(np.abs(x.astype(int) - y.astype(int)).max()) for x, y in zip(arrays_new, arrays_old)))
            check(f'clean_actual_pilot_exact_{w}x{h}', current[3] == previous[3] and clean_errors[-1] == 0 and g.boxes(w, h) == prior.boxes(w, h) and g.canvas_boxes(w, h) == prior.canvas_boxes(w, h))
            for condition in ('bright_130', 'dim_070', 'shift_12_m8'):
                whole, high, low, wh = g.load_views(root, image, condition)
                stressed = Image.fromarray(g.stress_rgb(a, condition))
                expected_whole = stressed.resize((448, 448), Image.Resampling.BILINEAR)
                expected_low = expected_whole.resize(wh, Image.Resampling.BILINEAR)
                check(f'shared_original_source_{w}x{h}_{condition}', np.array_equal(whole, expected_whole) and all(np.array_equal(v, np.asarray(stressed.crop(box).resize((448, 448), Image.Resampling.BILINEAR))) for v, box in zip(high, prior.boxes(w, h))) and all(np.array_equal(v, np.asarray(expected_low.crop(box).resize((448, 448), Image.Resampling.BILINEAR))) for v, box in zip(low, prior.boxes(w, h))))
            new_bright = g.load_views(root, image, 'bright_130')[1][0]
            wrong_bright = g.stress_rgb(previous[1][0], 'bright_130')
            wrong_order_differences.append(int(np.count_nonzero(new_bright != wrong_bright)))
        check('brightness_before_crop_is_observable', all(n > 0 for n in wrong_order_differences))

    # Load the actual pinned wrapper, bypass its constructor, and compare to a
    # separately loaded official call on raw synthetic features. No inference.
    official = module_from(backbone_path, 'official_crop6_independent_test')
    import torch
    check('CUDA_uninitialized_before_mask', not torch.cuda.is_initialized())
    rng = np.random.default_rng(1729)
    raw = rng.standard_normal((1024, 384)).astype(np.float32)
    raw[200:800, :20] += 9
    direct = official.DINOv2Wrapper.__new__(official.DINOv2Wrapper)
    np.random.seed(0)
    expected_keep = direct.compute_background_mask(raw, (32, 32), threshold=10, masking_type=True).reshape(32, 32)
    state = np.random.get_state()
    got = g.foreground_mask(raw, backbone_path)
    next_random = np.random.random(4)
    np.random.set_state(state)
    check('mask_preserves_callers_RNG_state', np.array_equal(next_random, np.random.random(4)))
    np.random.seed(999)
    again = g.foreground_mask(raw, backbone_path)
    check('official_raw_feature_mask_exact', np.array_equal(got, expected_keep))
    check('mask_independent_of_prior_RNG', np.array_equal(got, again))
    check('official_wrapper_no_model_constructed', not hasattr(g._official_wrapper(str(Path(backbone_path).resolve())), 'model'))
    check('CUDA_uninitialized_after_mask', not torch.cuda.is_initialized())
    return {'status': 'PASS', 'checks': checks, 'count': len(checks), 'geometry_sha256': sha(g.__file__), 'test_sha256': sha(__file__), 'prior_run_sha256': sha(prior_path), 'backbones_sha256': sha(backbone_path), 'clean_max_absolute_errors': clean_errors, 'wrong_stress_order_pixel_differences': wrong_order_differences, 'elapsed_seconds': time.monotonic() - started, 'CPU_only': True, 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'CUDA_initialized': torch.cuda.is_initialized(), 'model_construction': False, 'encoder_forward': False, 'real_GT_read': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior-run', type=Path, required=True)
    parser.add_argument('--backbone', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.prior_run, args.backbone)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
