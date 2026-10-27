"""CPU-only reconstruction audit of a sealed Stage A run; never runs an encoder.

Usage: python scripts/research/verify_probe_detectability.py --run ARTIFACTS
       --data NORMAL_DATA_ROOT --output NEW_RECEIPT.json
Edits are replayed from the frozen implementation; measurement formulas below
are independently expressed. This does not independently validate the encoder.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.diagnostics.probe_detectability import canonical, edited, anchors


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def maps(z):
    masked = z['raw'].astype(np.float64) * z['keep']
    score = float(np.sort(masked.ravel())[-10:].mean())
    return (gaussian_filter(cv2.resize(masked, (448, 448)), 4).astype(np.float32),
            gaussian_filter(cv2.resize(z['raw'].astype(np.float64), (448, 448)), 4).astype(np.float32), score)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    assert not a.output.exists(), 'Fresh audit output required'
    rec = read(a.run/'inference/receipt.json')
    for path, sha in rec['files'].items():
        assert digest(a.run/'inference'/path) == sha, path
    manifest = read(a.run/'manifest.json')
    assert digest(a.run/'manifest.json') == rec['manifest_sha256']
    for path, sha in rec['source_seal'].items():
        assert digest(ROOT/path) == sha, path
    rows = read(a.run/'inference/probes.json') + read(a.run/'inference/challenges.json')
    checked = 0
    maxerr = 0.
    def close(x, y):
        nonlocal maxerr
        err = abs(float(x)-float(y)); maxerr = max(maxerr, err)
        assert np.isclose(x, y, rtol=1e-9, atol=1e-10), (x, y)
    for base in read(a.run/'inference/bases.json'):
        image = base['image']
        source = next(s for s in manifest['samples'] if s['image'] == image)
        assert digest(a.data/image) == source['sha256']
        native = np.asarray(Image.open(a.data/image).convert('RGB'))
        baseid = hashlib.sha256(image.encode()).hexdigest()[:20]
        with np.load(a.run/'inference/arrays'/f'{baseid}_base.npz') as z:
            bm, br, bs = maps(z)
            rgb, keep, matches = z['rgb'], z['keep'], z['matches']
        assert np.array_equal(rgb, canonical(native))
        assert anchors(keep) == base['anchors']
        close(bs, base['score'])
        tau = manifest['thresholds'][base['class_name']]
        for row in [r for r in rows if r['image'] == image]:
            spot = base['anchors'][row['anchor']]
            changed, meta = edited(native, spot, row['family'], row['amplitude'], image)
            ergb = canonical(changed)
            assert hashlib.sha256(changed.tobytes()).hexdigest() == row['native_edit_sha256']
            assert hashlib.sha256(ergb.tobytes()).hexdigest() == row['canonical_sha256']
            assert meta['native_box'] == row['native_box']
            close(meta['clipped_fraction'], row['clipped_fraction'])
            with np.load(a.run/'inference/arrays'/(row['id']+'.npz')) as z:
                em, raw, score = maps(z)
                close(np.count_nonzero(z['keep'] != keep)/1024, row['mask_changed_fraction'])
                close(np.count_nonzero(z['matches'] != matches)/1024, row['nn_changed_fraction'])
            close(score, row['score'])
            if not spot['valid']:
                assert not row['informative']
                checked += 1
                continue
            x0, y0, x1, y1 = spot['box']
            roi = np.s_[y0:y1, x0:x1]
            diff = (ergb.astype(float)-rgb.astype(float))/255
            energy = np.sqrt(np.square(diff[roi]).mean())
            support = np.any(diff[roi] != 0, axis=2)
            delta = float((em-bm)[roi].mean())
            raw_delta = float((raw-br)[roi].mean())
            close(energy, row['energy']); close(delta, row['delta']); close(raw_delta, row['raw_delta'])
            assert row['informative'] == bool(energy > 1e-6)
            if energy > 1e-6:
                close(delta/energy, row['response']); close(raw_delta/energy, row['raw_response'])
            else:
                assert row['response'] is None
            before = float((bm[roi][support] > tau['map_threshold']).mean()) if support.any() else 0.
            after = float((em[roi][support] > tau['map_threshold']).mean()) if support.any() else 0.
            close(before, row['base_local_coverage']); close(after, row['edit_local_coverage'])
            assert row['base_hit'] == bool(bs > tau['threshold'] and before >= .1)
            assert row['target_hit'] == bool(score > tau['threshold'] and after >= .1)
            assert support.sum() == row['changed_pixels']
            assert np.any(diff != 0, axis=2).sum() == row['full_changed_pixels']
            gray = rgb[roi].astype(float).mean(2)/255
            close(tau['threshold']-bs, row['image_margin'])
            close(tau['map_threshold']-bm[roi].max(), row['local_margin'])
            close(-gray.std(), row['low_contrast'])
            close(-.5*(np.abs(np.diff(gray, axis=0)).mean()+np.abs(np.diff(gray, axis=1)).mean()), row['low_gradient'])
            mass = np.abs(em-bm); outside = mass.copy(); outside[roi] = 0
            close(outside.sum()/max(mass.sum(), 1e-20), row['outside_abs_mass_fraction'])
            checked += 1
    assert checked == 768
    result = dict(status='PASS', edited_rows=checked, source_images=32, checked_file_hashes=len(rec['files']),
                  maximum_absolute_error=maxerr, encoder_forwards=0, ground_truth_accessed=False,
                  verifier_sha256=digest(Path(__file__)), inference_receipt_sha256=digest(a.run/'inference/receipt.json'),
                  scope='Native edit replay, canonical hashes, map/score reconstruction, energy, signed response, hit/censor and controls; shared edit implementation, no independent encoder rerun')
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
