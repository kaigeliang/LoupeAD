"""Replay the fixed PCB image-score comparison over the six extended VisA classes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from evaluate_visa_pcb_pairs import detect_rows, digest, maps


def auc(rows):
    normal = np.array([x['scores'] for x in rows if x['label'] == 0])
    anomaly = np.array([x['scores'] for x in rows if x['label'] == 1])
    joined = np.concatenate([anomaly, normal])
    ranks = rankdata(joined, axis=0)
    n = len(anomaly)
    return ((ranks[:n].sum(axis=0) - n * (n + 1) / 2) / (n * len(normal))).tolist()


def evaluate(args):
    protocol_sha = digest(args.protocol.read_bytes())
    metadata = {}
    archive = {}
    inputs = {}
    for root in args.replay:
        payload = (root / 'replay.json').read_bytes()
        receipt = json.loads(payload)
        label = {'EXACT_NORMAL_MAP_REPLAY': 0, 'EXACT_ANOMALY_MAP_REPLAY': 1}[receipt['status']]
        group = maps(root, protocol_sha)
        assert not archive.keys() & group.keys()
        archive.update(group)
        for row in receipt['rows']:
            assert row['image'].startswith(row['category'] + '/')
            assert row['image'].split('/')[3] == ('Anomaly' if label else 'Normal')
            metadata.setdefault(row['category'], []).append({'image': row['image'], 'label': label})
        inputs[root.name] = {k: v for k, v in receipt.items() if k != 'rows'}
        inputs[root.name]['receipt_sha256'] = digest(payload)
    assert len(archive) == 1202
    categories = json.loads(args.protocol.read_bytes())['cohort']
    assert set(categories) == set(metadata)
    comparisons = {}
    for category in categories:
        result = detect_rows(metadata[category], archive)
        result['auroc'] = auc(result['rows'])
        result['counts'] = {label: sum(r['label'] == int(label) for r in result['rows']) for label in ('0', '1')}
        comparisons[category] = result
        print(category, result['fp'], result['tp'], result['lost'], result['gained'], result['auroc'], flush=True)
    sums = {key: np.sum([row[key] for row in comparisons.values()], axis=0).tolist()
            for key in ('fp', 'tp', 'lost', 'gained')}
    sums['macro_auroc'] = np.mean([row['auroc'] for row in comparisons.values()], axis=0).tolist()
    with args.out.open('x') as handle:
        json.dump(dict(
            implementation_sha256=digest(Path(__file__).read_bytes()), protocol_sha256=protocol_sha,
            comparisons=comparisons, totals=sums, replay=inputs,
            score_order=['raw_seed43', 'seed17_penalty', 'two_seed_penalty'],
        ), handle, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('replay', type=Path, nargs=3)
    evaluate(parser.parse_args())
