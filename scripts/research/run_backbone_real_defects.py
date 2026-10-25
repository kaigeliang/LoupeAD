"""Bounded frozen-backbone comparison. Prepare -> infer each model -> evaluate.

GT is used only by evaluate, after both inference receipts exist. No downloads,
training, automatic retries, output overwrites, or parameter search.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.course.common import read, save, sha, key

PROTOCOL = ROOT / 'research/outputs/backbone_real_defects_v1/protocol.json'


def require(value, message):
    if not value:
        raise RuntimeError(message)


def prepare(args, p):
    from PIL import Image
    source = ROOT / 'research/outputs/course_p1p2/manifest.json'
    require(sha(source) == p['source_manifest_sha256'], 'Source manifest changed')
    require(not args.output.exists(), 'Use a fresh output directory')
    m = read(source)
    selected, refs, counts = [], {}, {}
    for cls in p['classes']:
        refs[cls] = {str(s): m['classes'][cls]['references'][str(s)]['4'] for s in p['seeds']}
        union = {r for rs in refs[cls].values() for r in rs}
        ss = [dict(s) for s in m['samples'] if s['class_name'] == cls and
              (s['role'] in ('calibration', 'test') or s['image'] in union)]
        for s in ss:
            if s['image'] in union:
                require(s['role'] == 'train' and s['label'] == 0, 'Invalid reference role')
                s['role'] = 'reference'
            path = args.data / s['image']
            s['image_sha256'] = sha(path)
            with Image.open(path) as img:
                s['native_wh'] = list(img.size)
                img.convert('RGB').load()
            # Hash bytes for identity, do not inspect/segment masks here.
            s['mask_sha256'] = sha(args.data / s['mask']) if s['mask'] else None
        counts[cls] = {r: sum(s['role'] == r for s in ss) for r in ('reference', 'calibration', 'test')}
        require(counts[cls] == dict(reference=12, calibration=100, test=sum(p['test_counts'][cls])), 'Unexpected cohort count')
        require([sum(s['role'] == 'test' and s['label'] == y for s in ss) for y in (0, 1)] == p['test_counts'][cls], 'Class balance differs')
        require(all(s['label'] == 0 for s in ss if s['role'] != 'test'), 'Non-normal fitting input')
        selected.extend(ss)
    identities = {}
    for s in selected:
        prior = identities.setdefault(s['image_sha256'], s)
        require(prior['image'] == s['image'], 'Duplicate image content across selected roles/IDs')
    require(len(selected) == 846, 'Input count mismatch')
    save(args.output / 'manifest.json', dict(protocol_sha256=sha(PROTOCOL), samples=selected, references=refs, counts=counts))
    save(args.output / 'preflight.json', dict(status='CPU_PREFLIGHT_PASS', protocol_sha256=sha(PROTOCOL),
         manifest_sha256=sha(args.output / 'manifest.json'), image_files=846, test_images=510,
         image_decodes=846, mask_bytes_hashed_only=True, counts=counts, forward_images_per_model=1098,
         source_manifest_sha256=sha(source), training_updates=0, gpu_forwards=0))
    print(json.dumps(read(args.output / 'preflight.json')), flush=True)


def pinned_sources(assets):
    pins = read(ROOT / 'research/course/source_snapshots.json')
    result = {}
    for package in ('dinov2', 'AnomalyDINO'):
        for rel, expected in pins[package]['files'].items():
            if not rel.endswith('.py'):
                continue
            path = assets / 'third_party' / package / rel
            require(sha(path) == expected, 'Source changed: ' + str(path))
            result[package + '/' + rel] = expected
    return result


def load_inputs(args):
    p = read(PROTOCOL)
    m = read(args.output / 'manifest.json')
    pre = read(args.output / 'preflight.json')
    require(pre['manifest_sha256'] == sha(args.output / 'manifest.json'), 'Manifest changed after preflight')
    require(m['protocol_sha256'] == sha(PROTOCOL) == pre['protocol_sha256'], 'Protocol changed after preparation')
    for s in m['samples']:
        require(sha(args.data / s['image']) == s['image_sha256'], 'Input bytes changed')
    return p, m


def infer(args):
    wall_start = time.monotonic()
    p, m = load_inputs(args)
    spec = p['models'][args.model]
    out = args.output / args.model
    require(not out.exists(), 'No automatic rerun/overwrite')
    os.environ['XFORMERS_DISABLED'] = '1'
    os.environ['OMP_NUM_THREADS'] = '2'
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    from scipy.ndimage import gaussian_filter
    from research.course.models import top_score
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    require(torch.cuda.is_available(), 'CUDA required; no silent fallback')
    gpu_uuid = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    require(gpu_uuid == p['compute']['gpu_uuid'], 'Unexpected GPU identity')
    sources = pinned_sources(args.assets)
    sys.path[:0] = [str(args.assets / 'third_party' / n) for n in ('dinov2', 'AnomalyDINO')]
    from src.backbones import DINOv2Wrapper
    from src.utils import rotate_image
    if args.model == 'dinov2':
        from dinov2.hub.backbones import dinov2_vits14
        weights = args.assets / 'weights/dinov2_vits14_pretrain.pth'
        require(sha(weights) == spec['weight_sha256'], 'Wrong DINOv2 weights')
        model = dinov2_vits14(pretrained=False)
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        extract = lambda x: model.get_intermediate_layers(x)[0][0]
    else:
        import transformers
        require(transformers.__version__ == '4.56.2', 'Pinned Transformers version required')
        from transformers import DINOv3ViTModel
        require(args.weights is not None, 'Provide authorized local official HF folder')
        weights = args.weights / 'model.safetensors'
        require(sha(weights) == spec['weight_sha256'], 'Wrong DINOv3 weights')
        model = DINOv3ViTModel.from_pretrained(args.weights, local_files_only=True, attn_implementation='eager')
        require(model.config.patch_size == 16 and model.config.num_register_tokens == 4 and model.config.hidden_size == 384, 'Unexpected V3 configuration')
        extract = lambda x: model(pixel_values=x).last_hidden_state[0, 5:]
        for path in Path(transformers.__file__).parent.joinpath('models/dinov3_vit').glob('*.py'):
            sources['transformers/' + path.name] = sha(path)
        sources['dinov3/config.json'] = sha(args.weights / 'config.json')
    model = model.eval().requires_grad_(False).cuda()
    out.mkdir()
    start = wall_start
    count, encoder_seconds, scoring_seconds = 0, 0., 0.
    grid = spec['grid']
    torch.cuda.reset_peak_memory_stats()
    records, parity = [], []

    def guard():
        require(time.monotonic() - start < p['compute']['max_wall_seconds_per_model'], 'Wall budget exhausted; stop')

    def features(image, angle=0):
        nonlocal count, encoder_seconds
        guard()
        require(count < p['compute']['max_forward_images_per_model'], 'Forward budget exhausted')
        rgb = np.asarray(Image.open(args.data / image).convert('RGB').resize((448, 448), Image.Resampling.BILINEAR)).copy()
        if angle:
            rgb = rotate_image(rgb, angle)
        x = TF.normalize(TF.to_tensor(rgb), (.485, .456, .406), (.229, .224, .225))[None].cuda()
        torch.cuda.synchronize()
        t = time.monotonic()
        with torch.inference_mode():
            f = extract(x).cpu().numpy().astype(np.float32)
        torch.cuda.synchronize()
        encoder_seconds += time.monotonic() - t
        count += 1
        require(f.shape == (grid * grid, 384) and np.isfinite(f).all(), 'Unexpected patch tokens')
        return f

    try:
        for cls in p['classes']:
            ref_ids = sorted({r for rs in m['references'][cls].values() for r in rs})
            banks = {r: F.normalize(torch.from_numpy(np.concatenate([features(r, a) for a in p['angles']])).cuda(), dim=1) for r in ref_ids}
            samples = [s for s in m['samples'] if s['class_name'] == cls and s['role'] != 'reference']
            folder = out / cls
            folder.mkdir()
            for i, s in enumerate(samples):
                f = features(s['image'])
                np.random.seed(0)
                keep = DINOv2Wrapper.compute_background_mask(None, f, (grid, grid), threshold=10, masking_type=True).reshape(grid, grid)
                q = F.normalize(torch.from_numpy(f).cuda(), dim=1)
                distances, matches = {}, {}
                torch.cuda.synchronize()
                t = time.monotonic()
                with torch.inference_mode():
                    for r, bank in banks.items():
                        vals, inds = [], []
                        for chunk in q.split(128):
                            v, ix = (chunk @ bank.T).max(1)
                            vals.append((1 - v).clamp_min(0))
                            inds.append(ix)
                        distances[r] = torch.cat(vals).cpu().numpy()
                        matches[r] = torch.cat(inds).cpu().numpy()
                torch.cuda.synchronize()
                scoring_seconds += time.monotonic() - t
                if i == 0:
                    r = ref_ids[0]
                    expected = np.maximum(0, 1 - (q[:8].cpu().numpy() @ banks[r].cpu().numpy().T).max(1))
                    error = float(np.max(np.abs(expected - distances[r][:8])))
                    require(error < 2e-5, 'Independent CPU cosine parity failed')
                    row = dict(class_name=cls, cpu_cosine_max_error=error)
                    if args.model == 'dinov2':
                        old = args.assets / 'runs/course_p1p2_v1/features/common448' / (key(s['image'] + '|0') + '.npz')
                        require(old.exists(), 'Historical V2 parity feature missing')
                        with np.load(old) as z:
                            err = float(np.max(np.abs(z['features'] - f)))
                        require(err < 2e-5, 'V2 differs from frozen baseline extraction')
                        row['historical_feature_max_error'] = err
                    parity.append(row)
                payload = {'keep': keep}
                for seed in p['seeds']:
                    chosen = m['references'][cls][str(seed)]
                    stack = np.stack([distances[r] for r in chosen])
                    which = stack.argmin(0)
                    d = stack.min(0).reshape(grid, grid)
                    payload[f'raw_{seed}'] = d
                    payload[f'reference_{seed}'] = which.astype(np.uint8).reshape(grid, grid)
                    payload[f'patch_{seed}'] = np.stack([matches[r] for r in chosen])[which, np.arange(grid * grid)].astype(np.int32).reshape(grid, grid)
                    for head in ('pca10', 'raw'):
                        native = (np.where(keep, d, 0) if head == 'pca10' else d).astype(np.float64)
                        amap = gaussian_filter(cv2.resize(native, (448, 448), interpolation=cv2.INTER_LINEAR), sigma=4).astype(np.float32)
                        records.append(dict(image=s['image'], class_name=cls, role=s['role'], seed=seed, head=head,
                                            score=top_score(native), map_max=float(amap.max()), kept_fraction=float(keep.mean())))
                np.savez_compressed(folder / (key(s['image']) + '.npz'), **payload)
                if i % 50 == 0:
                    print(json.dumps(dict(model=args.model, class_name=cls, completed=i + 1, total=len(samples), forwards=count)), flush=True)
                guard()
            del banks, q
            torch.cuda.empty_cache()
        require(count == 1098 and len(records) == 4860, 'Incomplete model arm')
        require(sha(weights) == spec['weight_sha256'], 'Weights changed during run')
        save(out / 'scores.json', records)
        files = {str(x.relative_to(out)): sha(x) for x in sorted(out.rglob('*.npz'))}
        files['scores.json'] = sha(out / 'scores.json')
        save(out / 'receipt.json', dict(status='INFERENCE_COMPLETE', model=args.model, forwards=count,
             wall_seconds=time.monotonic() - start, encoder_seconds=encoder_seconds, scoring_seconds=scoring_seconds,
             peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
             bank_tokens_per_seed=4 * 8 * grid * grid, bank_bytes_per_seed=4 * 8 * grid * grid * 384 * 4,
             parameters=sum(x.numel() for x in model.parameters()), weight_sha256=sha(weights), torch=torch.__version__, gpu_uuid=gpu_uuid,
             runtime={n: __import__(n).__version__ for n in ('numpy', 'scipy', 'sklearn', 'PIL', 'cv2', 'torchvision')},
             runner_sha256=sha(Path(__file__)), protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(args.output / 'manifest.json'),
             source_hashes=sources, files=files, parity=parity, training_updates=0,
             timing_scope='shared A6000, not isolated; bank union resident; PCA/preprocessing included in wall but outside encoder/scoring segments'))
        print(json.dumps(dict(status='INFERENCE_COMPLETE', model=args.model, forwards=count, wall_seconds=time.monotonic()-start)), flush=True)
    except Exception as exc:
        save(out / 'failure.json', dict(status='FAILED_NO_AUTO_RETRY', error=str(exc), forwards=count,
             wall_seconds=time.monotonic()-start, protocol_sha256=sha(PROTOCOL), runner_sha256=sha(Path(__file__))))
        raise


def evaluate(args):
    """Read GT only after both model arms are frozen, verified, and complete."""
    import cv2
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter, label
    from research.course.metrics import image_metrics, threshold, PixelHistogram
    cv2.setNumThreads(1)
    p, m = load_inputs(args)
    dest = args.output / 'evaluation'
    require(not dest.exists(), 'Use existing evaluation; no silent overwrite')
    receipts, scores = {}, {}
    for name in p['models']:
        receipt = read(args.output / name / 'receipt.json')
        require(receipt['status'] == 'INFERENCE_COMPLETE' and receipt['forwards'] == 1098, 'Need both complete arms')
        require(receipt['protocol_sha256'] == sha(PROTOCOL) and receipt['manifest_sha256'] == sha(args.output / 'manifest.json'), 'Arm identity differs')
        for rel, digest in receipt['files'].items():
            require(sha(args.output / name / rel) == digest, 'Prediction bytes changed')
        receipts[name] = sha(args.output / name / 'receipt.json')
        scores[name] = read(args.output / name / 'scores.json')
    for s in m['samples']:
        if s['mask']:
            require(sha(args.data / s['mask']) == s['mask_sha256'], 'Mask bytes changed')
    dest.mkdir()
    cells, details, components, attrition = [], [], [], []
    for cls in p['classes']:
        tests = [s for s in m['samples'] if s['class_name'] == cls and s['role'] == 'test']
        ground_truth = {}
        for s in tests:
            if not s['label']:
                ground_truth[s['image']] = (np.zeros((448, 448), bool), None, None, None)
                continue
            native = np.asarray(Image.open(args.data / s['mask'])) > 0
            require(native.ndim == 2 and tuple(native.shape[::-1]) == tuple(s['native_wh']), 'Native GT mismatch')
            cc, n = label(native, np.ones((3, 3), dtype=np.uint8))
            area = np.bincount(cc.ravel(), minlength=n + 1)
            small = area * (448 ** 2 / native.size) <= 196
            small[0] = False
            resized_ids = np.asarray(Image.fromarray(cc.astype(np.int32)).resize((448, 448), Image.Resampling.NEAREST))
            visible = set(np.unique(resized_ids))
            attrition.append(dict(image=s['image'], native_components=n, invisible_after448=sum(i not in visible for i in range(1, n + 1)), small_native_components=int(small.sum())))
            gt448 = np.asarray(Image.fromarray(native.astype(np.uint8)).resize((448, 448), Image.Resampling.NEAREST)) > 0
            ground_truth[s['image']] = (gt448, cc, area, small)
        for name in p['models']:
            model_scores = scores[name]
            for head in ('pca10', 'raw'):
                for seed in p['seeds']:
                    group = [r for r in model_scores if r['class_name'] == cls and r['head'] == head and r['seed'] == seed]
                    lookup = {r['image']: r for r in group}
                    require(len(group) == 100 + len(tests) and len(lookup) == len(group), 'Incomplete score group')
                    cal = [r for r in group if r['role'] == 'calibration']
                    metrics = image_metrics([s['label'] for s in tests], [lookup[s['image']]['score'] for s in tests], [r['score'] for r in cal])
                    pixel_t = threshold([r['map_max'] for r in cal])
                    # Cosine distance is in [0,2], shared fixed histogram range.
                    hist = PixelHistogram(0, 2, bins=65536)
                    hist_fine = PixelHistogram(0, 2, bins=131072)
                    nsmall, small_joint, small_local, small_coverage = 0, 0, 0, 0.
                    for s in tests:
                        row = lookup[s['image']]
                        alert = row['score'] > metrics['threshold']
                        with np.load(args.output / name / cls / (key(s['image']) + '.npz')) as z:
                            d = z[f'raw_{seed}']
                            native_map = (np.where(z['keep'], d, 0) if head == 'pca10' else d).astype(np.float64)
                        amap = gaussian_filter(cv2.resize(native_map, (448, 448), interpolation=cv2.INTER_LINEAR), sigma=4).astype(np.float32)
                        require(abs(float(amap.max()) - row['map_max']) < 1e-7, 'Map reconstruction mismatch')
                        gt, cc, areas, small = ground_truth[s['image']]
                        hist.add(amap, gt)
                        hist_fine.add(amap, gt)
                        image_small, image_joint = 0, 0
                        if cc is not None:
                            lifted = cv2.resize(amap, tuple(s['native_wh']), interpolation=cv2.INTER_LINEAR)
                            hits = np.bincount(cc[(lifted > pixel_t) & (cc > 0)], minlength=len(areas))
                            for ix in range(1, len(areas)):
                                coverage = float(hits[ix] / areas[ix])
                                local = coverage >= .1
                                components.append(dict(model=name, class_name=cls, head=head, seed=seed, image=s['image'], component=ix,
                                                       area=int(areas[ix]), small=bool(small[ix]), coverage=coverage, local_hit=local, image_alert=alert, joint_hit=bool(alert and local)))
                                if small[ix]:
                                    nsmall += 1
                                    small_joint += int(alert and local)
                                    small_local += int(local)
                                    small_coverage += coverage
                                    image_small += 1
                                    image_joint += int(alert and local)
                        details.append(dict(model=name, class_name=cls, head=head, seed=seed, image=s['image'], label=s['label'],
                                            score=row['score'], threshold=metrics['threshold'], image_alert=alert,
                                            error=('FP' if alert else 'TN') if not s['label'] else ('TP' if alert else 'FN'),
                                            small_components=image_small, small_joint_hits=image_joint))
                    pixel = hist.result()
                    fine = hist_fine.result()
                    require(nsmall > 0, 'No small components in class; gate cannot be judged')
                    errors = {k: abs(pixel[k] - fine[k]) for k in ('pixel_ap', 'pixel_auroc', 'aupro_005', 'aupro_030')}
                    require(max(errors.values()) <= .002, 'Histogram approximation exceeds0.2pp; do not change bins after seeing scores')
                    cells.append(dict(model=name, class_name=cls, head=head, seed=seed, **metrics, **pixel,
                                      pixel_threshold=pixel_t, histogram_double_bins_abs_delta=errors,
                                      small_native_components=nsmall, small_joint_recall=small_joint / nsmall,
                                      small_local_recall=small_local / nsmall, small_mean_coverage=small_coverage / nsmall))
                    print(json.dumps(dict(stage='evaluate', model=name, class_name=cls, head=head, seed=seed)), flush=True)
    fields = ('fpr', 'recall', 'pixel_ap', 'aupro_005', 'small_joint_recall')
    def delta(head, field, cls=None, seed=None):
        means = {}
        for name in p['models']:
            vals = [c[field] for c in cells if c['model'] == name and c['head'] == head and
                    (cls is None or c['class_name'] == cls) and (seed is None or c['seed'] == seed)]
            means[name] = float(np.mean(vals))
        return means['dinov3'] - means['dinov2']
    diffs = {h: {f: delta(h, f) for f in fields} for h in ('pca10', 'raw')}
    d = diffs['pca10']
    gate = p['advance_gate']
    checks = dict(fpr=d['fpr'] <= gate['macro_fpr_delta_max'] + 1e-12,
                  image_recall=d['recall'] >= gate['macro_image_recall_delta_min'] - 1e-12,
                  pixel_ap=d['pixel_ap'] >= gate['macro_pixel_ap_delta_min'] - 1e-12,
                  aupro005=d['aupro_005'] >= gate['macro_aupro005_delta_min'] - 1e-12,
                  small_joint=d['small_joint_recall'] >= gate['macro_small_joint_recall_delta_min'],
                  class_protection=all(delta('pca10', 'small_joint_recall', cls=c) >= gate['per_class_small_joint_delta_min'] for c in p['classes']),
                  seeds=sum(delta('pca10', 'small_joint_recall', seed=s) > 0 for s in p['seeds']) >= gate['seed_small_joint_positive_min'],
                  raw_diagnostic=diffs['raw']['small_joint_recall'] >= gate['raw_head_small_joint_delta_min'] - 1e-12)
    save(dest / 'cells.json', cells)
    save(dest / 'image_decisions.json', details)
    save(dest / 'native_components.json', components)
    save(dest / 'mask_attrition.json', attrition)
    save(dest / 'summary.json', dict(status='EVALUATED_DEVELOPMENT_ONLY', checks=checks,
         decision='FOLLOWUP_SIGNAL_ONLY' if all(checks.values()) else 'NO_GO_FIXED_BACKBONE_REPLACEMENT',
         macro_deltas_v3_minus_v2=diffs, inference_receipt_sha256=receipts, protocol_sha256=sha(PROTOCOL),
         evaluator_sha256=sha(Path(__file__)), independent_review='PENDING', test_images=510,
         seed_repeats_are_not_independent_images=True, output_sha256={x.name: sha(x) for x in sorted(dest.glob('*.json'))}))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage', choices=('prepare', 'infer', 'evaluate'))
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--assets', type=Path)
    a.add_argument('--model', choices=('dinov2', 'dinov3'))
    a.add_argument('--weights', type=Path)
    args = a.parse_args()
    if args.stage == 'prepare':
        prepare(args, read(PROTOCOL))
    elif args.stage == 'infer':
        require(args.model and args.assets, '--model and --assets required')
        infer(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
