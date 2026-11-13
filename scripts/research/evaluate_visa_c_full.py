"""Combine the verified VisA C score comparisons for all twelve test classes."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_visa_c_image_screen import auc
from evaluate_visa_pcb_pairs import checked, detect_rows, digest, maps


def summarize(comparisons):
    sums = {name: np.sum([row[name] for row in comparisons.values()], axis=0).tolist()
            for name in ('fp', 'tp', 'lost', 'gained')}
    sums['macro_auroc'] = np.mean([row['auroc'] for row in comparisons.values()], axis=0).tolist()
    return sums


def run(args):
    protocol = args.protocol.read_bytes()
    p = json.loads(protocol)
    pins = p['pins']
    prior = json.loads(checked(args.prior, pins['previous_six_scores']))
    manifest = json.loads(checked(args.visa12, pins['visa12_manifest']))
    test = {x['image']: (x['class_name'], x['label']) for x in manifest['samples'] if x['role'] == 'test'}
    raw_receipt = (args.replay / 'replay.json').read_bytes()
    receipt = json.loads(raw_receipt)
    assert receipt['status'] == 'VISA_ORIGINAL_SIX_SCORE_REPLAY'
    assert receipt['recovery_protocol_sha256'] == digest(protocol)
    counters = receipt['counters']
    assert counters['fresh'] + counters['cached'] == 1528
    assert 0 <= counters['fresh'] <= p['budget']['forward_cap']
    assert counters['map_sha_exact'] == 2880 and counters['map_sha_unmatched'] == 0
    archive = maps(args.replay, pins['spatial_protocol'], expected_forwards=counters['fresh'])
    original = {}
    for category in p['remaining_classes']:
        rows = [r for r in receipt['rows'] if r['category'] == category]
        result = detect_rows(rows, archive)
        result['auroc'] = auc(result['rows'])
        result['counts'] = {str(label): sum(r['label'] == label for r in rows) for label in (0, 1)}
        original[category] = result
    extended = prior['comparisons']
    assert not original.keys() & extended.keys()
    combined = {**original, **extended}
    evaluated = {}
    for category, result in combined.items():
        for row in result['rows']:
            assert row['image'] not in evaluated
            evaluated[row['image']] = (category, row['label'])
    assert evaluated == test and len(evaluated) == 2162 and len(combined) == 12
    result = dict(
        protocol_sha256=digest(protocol), evaluator_sha256=digest(Path(__file__).read_bytes()),
        producer_sha256=digest(Path(__file__).with_name('evaluate_visa_pcb_pairs.py').read_bytes()),
        original_replay_sha256=digest(raw_receipt), prior_six_sha256=pins['previous_six_scores'],
        recovery={k: v for k, v in receipt.items() if k != 'rows'},
        totals={'original_six': summarize(original), 'extended_six': summarize(extended),
                'visa12': summarize(combined)},
        score_order=prior['score_order'], comparisons=combined,
    )
    with args.out.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(result['totals'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'prior', 'visa12', 'replay', 'out'):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
