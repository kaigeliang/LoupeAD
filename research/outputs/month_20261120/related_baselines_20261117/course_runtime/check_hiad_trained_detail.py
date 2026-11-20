"""Audit actual trained thumbnail and patch banks in the paired candle cells."""
import json
from pathlib import Path

import numpy as np
import torch


def checkpoint(path):
    result = torch.load(path, map_location='cpu', weights_only=False)
    return result, np.asarray(result['patch_features'])


def audit():
    root = Path(__file__).resolve().parent.parent
    rows = []
    for shot in (1, 2, 4, 8):
        cell = f'candle_s0_k{shot}'
        high = root / 'outputs' / cell / 'checkpoints'
        low = root / 'outputs_low_detail' / cell / 'checkpoints'
        assert (high / 'tasks.json').read_bytes() == (low / 'tasks.json').read_bytes(), cell
        for name in sorted(high.glob('*_weight.pkl')):
            h_state, h_bank = checkpoint(name)
            l_state, l_bank = checkpoint(low / name.name)
            assert h_state['fusion_weights'] == l_state['fusion_weights']
            assert h_bank.shape == l_bank.shape, (cell, name.name)
            rows.append({'cell': cell, 'task': name.stem, 'size': list(h_bank.shape),
                         'exactly_equal': bool(np.array_equal(h_bank, l_bank)),
                         'max_abs_diff': float(np.max(np.abs(h_bank - l_bank)))})
    thumbs = [row for row in rows if row['task'] == 'thumbnail_weight']
    crops = [row for row in rows if row['task'] != 'thumbnail_weight']
    assert len(thumbs) == 4 and len(crops) == 64
    return {'status': 'AUDITED', 'thumbnail_exact_cells': sum(row['exactly_equal'] for row in thumbs),
            'changed_crop_banks': sum(not row['exactly_equal'] for row in crops), 'banks': rows}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
