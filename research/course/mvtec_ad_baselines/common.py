"""Classic MVTec AD execution contract. Import/preflight never imports a model."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / 'research/course/mvtec_ad_baselines/protocol.json'
MANIFEST = ROOT / 'research/course/mvtec_ad_v1/manifest.json'
REVIEW = ROOT / 'research/course/mvtec_ad_v1/review_receipt.json'
DATA = ROOT / 'data/mvtec_ad/raw'
RUN = ROOT / 'runs/course_p1p2_mvtec_ad_v1'
OUT = ROOT / 'research/outputs/course_p1p2_mvtec_ad_v1'
CLASSES = ('bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
           'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper')
AC_PROMPT = 'third_party/AnomalyCLIP/checkpoints/9_12_4_multiscale/epoch_15.pth'
AD_MASKING = {cls: cls in ('capsule', 'hazelnut', 'pill', 'screw', 'toothbrush') for cls in CLASSES}
BASELINE_PROTOCOL_SHA = '440a147db2604f0bd9a88a956db01bdebf27f9b2316ddb48da865c959fff4e26'
SOURCE_PINS_SHA = 'f46ac34f65df79e274037d5398330fa105f49cb9fcb778dfda0237cc2562ced9'
EXPECTED_WEIGHTS = {
    'weights/dinov2_vits14_pretrain.pth': 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9',
    'weights/ViT-L-14-336px.pt': '3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02',
    AC_PROMPT: '94ce202da3e6486a864b904fdfed5057de75846c5834e446fd1d2fe7f97acb44',
}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+x)))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def safe_path(root, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts and str(rel) not in ('', '.'), 'Unsafe relative path')
    path = root / rel
    require(path.resolve().is_relative_to(root.resolve()), 'Path escapes dataset root')
    return path


def key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


def config_id(method, track='common448', k=None, seed=None):
    return f'{method}_{track}' + (f'_k{k}_s{seed}' if k is not None else '')


def configurations(p):
    return [config_id('template'), config_id('template_noalign'), config_id('ae'),
            config_id('ac'), config_id('ac', 'native_ac518')] + [
        config_id('ad', track, k, seed) for track in ('common448', 'native_ad448')
        for k in p['shots'] for seed in p['seeds']]


def validate_contract(p, m):
    """Validate identities and budgets without opening any image or GT file."""
    require(set(p['classes']) == set(p['execution_classes']) == set(CLASSES)
            and len(p['classes']) == len(p['execution_classes']) == 15, 'Classic fifteen classes required')
    require(set(m['classes']) == set(CLASSES) and m['audit_status'] in ('PASS', 'VERIFIED')
            and m.get('fixture_only') is False, 'Formal manifest required; fixtures cannot execute')
    require(p['normal_calibration_per_class'] == 20 and p['normal_validation_per_class'] == 10,
            'Frozen normal budget is 20 calibration plus 10 validation')
    require(p['seeds'] == [17, 29, 43] and p['shots'] == [1, 2, 4, 8] and p['target_fpr'] == .05,
            'Frozen shots/seeds/alpha changed')
    require(p['weights'] == EXPECTED_WEIGHTS, 'Weight set/hash changed; no MVTec-trained prompt fallback')
    require(p['ac']['auxiliary_training_dataset'] == 'VisA' and p['ac']['target_dataset'] == 'MVTec AD',
            'AnomalyCLIP must use VisA-trained prompts for target MVTec AD')
    baseline_path = ROOT / 'research/course/protocol.json'
    require(sha(baseline_path) == p['baseline_protocol_sha256'] == BASELINE_PROTOCOL_SHA, 'Baseline protocol changed')
    old = read(baseline_path)
    for name in ('geometry', 'template', 'ae', 'tracks'):
        require(p[name] == old[name], 'Frozen baseline algorithm changed: ' + name)
    for section in ('ad', 'evaluation'):
        for name, value in old[section].items():
            require(p[section][name] == value, 'Frozen baseline algorithm changed: ' + section + '.' + name)
    require(p['ad']['masking_by_class'] == AD_MASKING
            and all(type(x) is bool for x in p['ad']['masking_by_class'].values()),
            'Official MVTec agnostic masking policy required')
    for name in ('backbone', 'features_list', 'dpam_layer', 'n_ctx', 'depth', 't_n_ctx', 'sigma', 'image_readout', 'target_references'):
        require(p['ac'][name] == old['ac'][name], 'Frozen AC algorithm changed: ' + name)
    require(p['source_pins'] == 'research/course/source_snapshots.json'
            and sha(ROOT / p['source_pins']) == SOURCE_PINS_SHA, 'Official source pin set changed')
    resources = p['resources']
    require(isinstance(resources['gpu_uuid'], str) and resources['gpu_uuid'].startswith('GPU-')
            and type(resources['allow_shared_gpu']) is bool, 'Explicit GPU UUID/shared policy required')
    require(0 < resources['max_model_wall_seconds'] <= 14400
            and 0 < resources['max_gpu_allocated_bytes'] <= 6*1024**3
            and 0 < resources.get('gpu_memory_fraction', .15) <= .15
            and 0 < resources['minimum_runtime_free_disk_gib'], 'Resource ceiling changed')
    samples = {}
    masks = set()
    for row in m['samples']:
        image, cls, role = row['image'], row['class_name'], row['role']
        require(cls in CLASSES and image not in samples, 'Duplicate image or unknown class')
        safe_path(DATA, image)
        require(Path(image).parts[0] == cls, 'Image class/path mismatch')
        require(role in ('train', 'validation', 'calibration', 'test'), 'Unknown role')
        require(type(row['label']) is int and row['label'] in (0, 1), 'Invalid label declaration')
        require(isinstance(row['image_audit']['sha256'], str) and len(row['image_audit']['sha256']) == 64,
                'Missing image content hash')
        if role != 'test':
            require(row['label'] == 0 and row['mask'] is None, 'Non-normal image outside test')
            require(Path(image).parts[1:3] == ('train', 'good'), 'Normal partition must use official train/good')
        else:
            require(Path(image).parts[1] == 'test', 'Test identity outside official test split')
            require((Path(image).parts[2] == 'good') == (row['label'] == 0), 'Test folder/label metadata mismatch')
        if row['label'] == 0:
            require(row['mask'] is None, 'Normal image unexpectedly has a mask')
        else:
            mask = row['mask']
            safe_path(DATA, mask)
            expected = str(Path(cls) / 'ground_truth' / Path(image).parts[2] / (Path(image).stem + '_mask.png'))
            require(mask == expected and mask not in masks, 'Anomalous mask mapping/identity mismatch')
            require(isinstance(row['mask_audit']['sha256'], str) and len(row['mask_audit']['sha256']) == 64,
                    'Missing mask content hash declaration')
            masks.add(mask)
        samples[image] = row
    for cls, spec in m['classes'].items():
        partition = {}
        for role, field in [('train', 'train'), ('validation', 'validation'), ('calibration', 'calibration'), ('test', 'test')]:
            ids = spec[field]
            require(len(ids) == len(set(ids)), 'Duplicate partition identity')
            expected = {x for x, r in samples.items() if r['class_name'] == cls and r['role'] == role}
            require(set(ids) == expected and expected, 'Partition/sample mismatch or empty cohort')
            for image in ids:
                require(image not in partition, 'Partitions overlap')
                partition[image] = role
        require(len(spec['calibration']) == 20 and len(spec['validation']) == 10 and len(spec['train']) > 8,
                'Normal partition cannot support budget and varying K8 references')
        require(set(spec['references']) == {'17', '29', '43'}, 'Unexpected reference seeds')
        for seed, by_k in spec['references'].items():
            require(set(by_k) == {'1', '2', '4', '8'}, 'Unexpected shot choices')
            full = by_k['8']
            require(len(full) == len(set(full)) == 8 and set(full) <= set(spec['train']), 'Reference pool invalid')
            for k in p['shots']:
                require(by_k[str(k)] == full[:k], 'References are not nested')
        require(len({tuple(sorted(spec['references'][s]['8'])) for s in ('17', '29', '43')}) == 3,
                'K8 seeds must represent three distinct reference sets')
    require(len(configurations(p)) == 29, 'Configuration matrix changed')
    counts = expected_counts(p, m)
    require(counts['class_configurations'] == p['expected_class_configurations']
            and counts['prediction_records'] == p['expected_prediction_records'],
            'Derived matrix counts differ from frozen protocol')
    return p, m


def protocol():
    p, m = read(PROTOCOL), read(MANIFEST)
    require(p['accepted_data_manifest'] == 'research/course/mvtec_ad_v1/manifest.json', 'Unexpected data manifest path')
    require(sha(MANIFEST) == p['accepted_data_manifest_sha256'], 'Reviewed manifest changed')
    require(m['protocol_sha256'] == p['data_protocol_sha256']
            == sha(ROOT/'research/course/mvtec_ad_v1/protocol.json'), 'Data partition protocol changed')
    require(p['accepted_review'] == 'research/course/mvtec_ad_v1/review_receipt.json'
            and sha(REVIEW) == p['accepted_review_sha256'], 'Data review changed')
    review = read(REVIEW)
    require(review.get('verification_status') == 'VERIFIED' and review.get('manifest_sha256') == sha(MANIFEST),
            'Independent data review must verify the exact manifest')
    return validate_contract(p, m)


def expected_counts(p, m):
    queries = sum(r['role'] in ('calibration', 'test') for r in m['samples'])
    return dict(class_configurations=len(m['classes']) * len(configurations(p)),
                prediction_records=queries * len(configurations(p)), query_images=queries,
                calibration_images=sum(r['role'] == 'calibration' for r in m['samples']),
                test_images=sum(r['role'] == 'test' for r in m['samples']))


def weight_path(relative):
    p = read(PROTOCOL)
    require(p['weights'] == EXPECTED_WEIGHTS and relative in EXPECTED_WEIGHTS, 'Unapproved weight configuration')
    require(p['ac']['auxiliary_training_dataset'] == 'VisA' and p['ac']['target_dataset'] == 'MVTec AD', 'Wrong AC provenance')
    path = ROOT / relative
    require(sha(path) == p['weights'][relative], 'Weight identity mismatch: ' + relative)
    return path


@lru_cache(maxsize=1)
def image_declarations():
    return {r['image']: r['image_audit']['sha256'] for r in read(MANIFEST)['samples']}


def verified_image_path(image):
    path = safe_path(DATA, image)
    require(image in image_declarations() and sha(path) == image_declarations()[image],
            'Source image content differs from reviewed manifest: ' + image)
    return path


@lru_cache(maxsize=1)
def identity():
    p, _ = protocol()
    paths = ['scripts/mvtec_ad/run_baselines.py', 'scripts/mvtec_ad/run_pipeline.py',
             'scripts/mvtec_ad/prepare_dataset.py',
             'scripts/mvtec_ad/evaluate.py', 'research/course/mvtec_ad_baselines/common.py',
             'research/course/mvtec_ad_baselines/models.py', 'research/course/mvtec_ad_baselines/protocol.json',
             'research/course/mvtec_ad_v1/manifest.json', 'research/course/mvtec_ad_v1/review_receipt.json',
             'research/course/mvtec_ad_v1/protocol.json',
             'research/course/source_snapshots.json', 'research/course/protocol.json',
             'research/course/metrics.py', 'research/course/operating.py', 'research/course/p1_operating_mask_protocol.json',
             'scripts/p1/run_diagnostic.py', 'scripts/p1/common.py']
    paths += [str(x.relative_to(ROOT)) for x in sorted((ROOT / 'research/diagnostics').glob('*.py'))]
    hashes = {path: sha(ROOT / path) for path in paths}
    for repo, pin in read(ROOT / p['source_pins']).items():
        actual = {path: sha(ROOT / 'third_party' / repo / path) for path in pin['files']}
        require(actual == pin['files'], 'Official source identity changed: ' + repo)
        hashes['official_source_tree/' + repo] = hashlib.sha256(json.dumps(actual, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    for path in p['weights']:
        hashes[path] = sha(weight_path(path))
    environment = {}
    for package in ('torch', 'torchvision', 'numpy', 'Pillow', 'scipy', 'opencv-python', 'faiss-cpu'):
        try:
            environment[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            environment[package] = 'NOT_INSTALLED_AS_THIS_DISTRIBUTION'
    payload = dict(schema='mvtec-ad-baseline-identity-v1', input_code_weight_sha256=hashes, environment=environment)
    payload['identity_sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return payload


def assure_identity():
    value = identity()
    require(not RUN.is_symlink() and RUN.resolve().is_relative_to(ROOT.resolve()), 'Run must be isolated inside this worktree')
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / 'run_identity.json'
    if path.exists():
        require(read(path) == value, 'Run/cache identity mismatch; never adopt incompatible artifacts')
    else:
        require(not any((RUN / n).exists() for n in ('predictions', 'features', 'ae', 'rgb448')), 'Unidentified cache exists')
        save(path, value)
    return value


def preflight():
    """CPU read-only qualification: hashes normal images, never opens test/GT bytes."""
    result = dict(status='NOT_READY', new_model_forwards=0, test_images_read=0, gt_masks_read=0, failures=[])
    try:
        p, m = protocol()
        result['expected_counts'] = expected_counts(p, m)
        result['protocol_sha256'], result['manifest_sha256'] = sha(PROTOCOL), sha(MANIFEST)
        result['identity_sha256'] = identity()['identity_sha256']
        checked = 0
        for row in m['samples']:
            if row['role'] == 'test':
                continue
            require(sha(safe_path(DATA, row['image'])) == row['image_audit']['sha256'], 'Normal image hash mismatch: ' + row['image'])
            checked += 1
        result['normal_image_hashes_verified'] = checked
        reserve = p['resources'].get('minimum_free_disk_gib', p['resources'].get('min_free_disk_gib'))
        require(type(reserve) in (int, float) and reserve > 0, 'Disk reserve must be frozen')
        result['free_disk_bytes'] = shutil.disk_usage(ROOT).free
        require(result['free_disk_bytes'] >= reserve * 1024**3, 'Insufficient planned free disk reserve')
        result['status'] = 'PASS_CPU_PREFLIGHT'
        result['scope'] = 'Metadata, pinned sources/weights and normal file hashes only; test payloads, GPU/model parity and complete baseline results NOT_RUN'
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result['failures'].append(dict(type=type(exc).__name__, message=str(exc)))
    return result


def progress(stage, **kwargs):
    value = dict(stage=stage, updated_unix=time.time(), **kwargs)
    save(RUN / f'{stage}_progress.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def cpu_jobs(worker, jobs, workers=4):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [future.result() for future in [pool.submit(worker, *args) for args in jobs]]
