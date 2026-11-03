"""Post-hoc audit: reconstruct development GT-grid coverage of frozen query masks."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from common import OUT, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    selection = json.loads((OUT / 'selection_manifest.json').read_text())
    rows = json.loads((run / 'analysis/patch_trace_summary.json').read_text())
    records = {(r['image'], r['seed'], r['k']): r for r in rows if 'annotated_cells' in r}
    if len(records) != 288:
        raise ValueError('TRACE_SUMMARY_COUNT_MISMATCH')
    checksums = hashlib.sha256()
    by_class = collections.defaultdict(list)
    images = []
    compared = 0
    def load(path):
        checksums.update(str(path.relative_to(run)).encode() + b'\0' + sha256(path).encode() + b'\n')
        return np.load(path)
    for row in selection['samples']:
        if row['role'] != 'development_query' or row['label'] != 'anomaly':
            continue
        image, cls = row['image'], row['class_name']
        token = hashlib.sha256(image.encode()).hexdigest()[:16]
        gt = load(run / f'gt_analysis_{token}.npz')['gt_cell_occupancy'].ravel() > 0
        if not gt.any():
            raise ValueError('UNIDENTIFIABLE_EMPTY_GT_GRID')
        baseline_mask = None
        for seed in (17, 29, 43):
            for k in (1, 4):
                trace = load(run / cls / f'seed{seed}' / f'k{k}' / 'A0_rotation' / f'{token}.npz')
                keep = trace['query_keep_mask'].ravel().astype(bool)
                if len(keep) != len(gt) or (baseline_mask is not None and not np.array_equal(keep, baseline_mask)):
                    raise ValueError('QUERY_MASK_IDENTITY_FAIL')
                baseline_mask = keep
                n = int(gt.sum()); masked = int(np.sum(gt & ~keep))
                old = records[(image, seed, k)]
                if n != old['annotated_cells'] or masked != old['masked_out_annotated_cells']:
                    raise ValueError('PRIOR_TRACE_SUMMARY_MISMATCH')
                compared += 1
        images.append({'image': image, 'class': cls, 'annotated_cells': n, 'masked_cells': masked})
        by_class[cls].append((n, masked))
    if len(images) != 48 or compared != 288:
        raise ValueError('IMAGE_OR_CONFIGURATION_COUNT_MISMATCH')
    class_summary = {c: {'images': len(v), 'images_with_masked_cells': sum(m > 0 for n,m in v),
                         'images_with_all_gt_cells_masked': sum(m == n for n,m in v),
                         'annotated_cells': sum(n for n,m in v), 'masked_cells': sum(m for n,m in v)}
                     for c,v in sorted(by_class.items())}
    print(json.dumps({'status':'PASS_SAVED_GRID_RECONSTRUCTION', 'images':len(images), 'paired_configurations':compared,
                      'images_with_masked_cells':sum(x['masked_cells'] > 0 for x in images),
                      'images_with_all_gt_cells_masked':sum(x['masked_cells'] == x['annotated_cells'] for x in images),
                      'class_summary':class_summary, 'images_with_masked_cell_details':[x for x in images if x['masked_cells'] > 0],
                      'selection_sha256':sha256(OUT / 'selection_manifest.json'),
                      'previous_summary_sha256':sha256(run / 'analysis/patch_trace_summary.json'),
                      'auditor_sha256':sha256(__file__), 'read_file_digest_sha256':checksums.hexdigest(),
                      'scope':'Post-hoc exposed development grid audit; GT occupancy and query masks are reused saved artifacts, not independently rebuilt from images. No scores, confirmation data, mask-free performance, or causality evaluated.'}, indent=2))


if __name__ == '__main__':
    main()
