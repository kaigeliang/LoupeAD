"""Post-hoc fixed K4 operating-point audit using already sealed development scores."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / 'research/outputs/source_consensus_screen_v1/attempt01/scores.json'
SELECTION = ROOT / 'research/outputs/p1_cpu_prep/selection_manifest.json'
MASK_AUDIT = ROOT / 'research/outputs/rotref_minimal_v1/posthoc_query_mask_audit.json'
SEEDS = (17, 29, 43)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    scores = json.loads(SCORES.read_text())
    selection = json.loads(SELECTION.read_text())
    mask_audit = json.loads(MASK_AUDIT.read_text())
    labels = {r['image']: r['label'] for r in selection['samples']}
    mask_images = {r['image'] for r in mask_audit['images_with_masked_cell_details']}
    calibration = collections.defaultdict(list)
    queries = collections.defaultdict(dict)
    for row in scores:
        if row['arm'] != 'global_1nn' or row['k'] != 4:
            continue
        key = (row['class_name'], row['seed'])
        if row['role'] == 'calibration':
            calibration[key].append(row['score'])
        elif row['role'] == 'development_query':
            image = row['image']
            if row['seed'] in queries[(row['class_name'], image, labels[image])]:
                raise ValueError('DUPLICATE_QUERY_SEED')
            queries[(row['class_name'], image, labels[image])][row['seed']] = row['score']
    if len(calibration) != 12 or any(len(v) != 32 for v in calibration.values()) or len(queries) != 96:
        raise ValueError('UNEXPECTED_INPUT_COUNTS')
    # Frozen alpha=.05 conformal rank is ceil((32+1)*.95)=32: the maximum.
    thresholds = {key: max(v) for key, v in calibration.items()}
    by_class = collections.defaultdict(lambda: {'normal': [], 'anomaly': []})
    for (cls, image, label), seed_scores in queries.items():
        if set(seed_scores) != set(SEEDS):
            raise ValueError('MISSING_REFERENCE_SEED')
        decisions = [seed_scores[seed] > thresholds[(cls, seed)] for seed in SEEDS]
        item = {'image': image, 'positive_by_seed': decisions}
        if label == 'anomaly':
            item['has_masked_gt_cells'] = image in mask_images
        by_class[cls][label].append(item)
    result = {}
    for cls, groups in sorted(by_class.items()):
        if len(groups['normal']) != 12 or len(groups['anomaly']) != 12:
            raise ValueError('UNEXPECTED_CLASS_COUNTS')
        normals, anomalies = groups['normal'], groups['anomaly']
        persistent_misses = [x for x in anomalies if not any(x['positive_by_seed'])]
        persistent_fp = [x for x in normals if all(x['positive_by_seed'])]
        result[cls] = {'normal_count': len(normals), 'anomaly_count': len(anomalies),
                       'anomaly_missed_all_three_seeds': len(persistent_misses),
                       'normal_false_positive_all_three_seeds': len(persistent_fp),
                       'normal_false_positive_any_seed': sum(any(x['positive_by_seed']) for x in normals),
                       'persistent_misses_with_masked_gt_cells': sum(x['has_masked_gt_cells'] for x in persistent_misses),
                       'persistent_miss_images': [x['image'] for x in persistent_misses]}
    print(json.dumps({'status': 'POSTHOC_DEVELOPMENT_ONLY', 'classes': result,
                      'persistent_misses_total': sum(v['anomaly_missed_all_three_seeds'] for v in result.values()),
                      'persistent_fp_total': sum(v['normal_false_positive_all_three_seeds'] for v in result.values()),
                      'persistent_misses_with_masked_gt_cells_total': sum(v['persistent_misses_with_masked_gt_cells'] for v in result.values()),
                      'normal_threshold': 'per class and seed maximum of 32 calibration scores; strict query score > threshold',
                      'scores_sha256': sha(SCORES), 'selection_sha256': sha(SELECTION), 'mask_audit_sha256': sha(MASK_AUDIT),
                      'auditor_sha256': sha(Path(__file__)),
                      'scope': 'Exploratory post-hoc K4 development audit on 12 normal and 12 anomaly queries/class; same image repeated across 3 reference seeds. No causal attribution, independent FPR estimate, threshold selection, confirmation, or pixel localization conclusion.'}, indent=2))


if __name__ == '__main__':
    main()
