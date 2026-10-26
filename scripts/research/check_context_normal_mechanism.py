"""Bounded CPU-only check of cached ContextNormal features; no model imports.

Core is supplied from its frozen commit and verified against selection.json.
The query labels/GT are diagnostic oracles, never threshold-fitting inputs.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from PIL import Image


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def payload(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for arg in ['selection', 'core', 'raw', 'normal-export', 'test-export', 'output']:
        ap.add_argument('--'+arg, required=True, type=Path)
    a = ap.parse_args()
    start = time.monotonic()
    s = json.loads(a.selection.read_text())
    assert sha(a.core) == s['core_source_sha256']
    assert sha(a.normal_export/'bundle.json') == s['normal_bundle_sha256']
    assert sha(a.test_export/'bundle.json') == s['test_bundle_sha256']
    spec = importlib.util.spec_from_file_location('frozen_context_core', a.core)
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    spec.loader.exec_module(core)
    a.output.mkdir(parents=True, exist_ok=True)
    assert not (a.output/'matches.json').exists(), 'Never overwrite a completed run'
    checked = {}
    masks = {}

    def rgbcheck(row):
        p = a.raw/row['image_id']
        assert sha(p) == row['source_image_file_sha256'], p
        im = Image.open(p).convert('RGB')
        if 'view_payload_sha256' in row:
            assert list(im.size) == row['native_wh']
            assert payload(np.asarray(im)) == row['source_rgb_payload_sha256']
            for box, expected in zip(row['boxes_native_half_open'], row['view_payload_sha256']):
                v = im.crop(box).resize((448,448), Image.Resampling.BILINEAR)
                assert payload(np.asarray(v)) == expected

    def load(row, root):
        p = root/row['H']['path']
        arr = np.load(p, allow_pickle=False)
        assert arr.shape == (4,32,32,384) and arr.dtype == np.float32
        if str(p) not in checked:
            assert sha(p) == row['H']['sha256']
            assert payload(arr) == row['H']['payload_sha256']
            assert np.isfinite(arr).all()
            assert np.max(np.abs(np.linalg.norm(arr.astype(np.float64), axis=-1)-1)) <= 2e-5
            checked[str(p)] = row['H']['sha256']
        return arr

    points = []
    for i, (ab, no) in enumerate(zip(s['query']['Anomaly'], s['query']['Normal']), 1):
        rgbcheck(ab); rgbcheck(no)
        mp = a.raw/ab['image_id'].replace('/Images/', '/Masks/').replace('.JPG', '.png')
        mask = Image.open(mp).convert('L')
        assert list(mask.size) == ab['native_wh'] and np.asarray(mask).max() > 0
        masks[str(mp)] = sha(mp)
        grids = []
        for box in ab['boxes_native_half_open']:
            v = np.asarray(mask.crop(box).resize((448,448), Image.Resampling.NEAREST)) > 0
            grids.append(v.reshape(32,14,32,14).mean(axis=(1,3)))
        candidates = []
        for t,r,c in core.complete_cells():
            center = float(grids[t][r,c])
            if center <= 0:
                continue
            outer = float(np.mean([grids[t][r+dy,c+dx] for sector in core.SECTORS for dy,dx in sector]))
            candidates.append(dict(cell=[int(t),int(r),int(c)], center_GT_fraction=center, ring_GT_fraction=outer))
        assert candidates, 'No complete-ring GT token: record failure; no replacement'
        clean = [x for x in candidates if x['ring_GT_fraction'] == 0]
        chosen = sorted(clean or candidates, key=lambda x:(-x['center_GT_fraction'],x['ring_GT_fraction'],x['cell']))[0]
        for label,row in [(1,ab),(0,no)]:
            points.append(dict(point_id=f'P{i:02d}'+('A' if label else 'N'), pair=i, label=label,
                               image_id=row['image_id'], cell=chosen['cell'], metadata=row,
                               center_GT_fraction=chosen['center_GT_fraction'] if label else 0.,
                               ring_GT_fraction=chosen['ring_GT_fraction'] if label else 0.,
                               clean_ring_candidate_available=bool(clean) if label else True))
    (a.output/'points.json').write_text(json.dumps(points,indent=2)+'\n')
    batches = [core.describe_tokens(load(p['metadata'],a.test_export),[p['cell']]) for p in points]
    batch = core.TokenBatch(np.concatenate([b.cells for b in batches]),
                            np.concatenate([b.context for b in batches]), np.concatenate([b.center for b in batches]),
                            np.concatenate([b.valid for b in batches]), sum([b.reasons for b in batches],[]),
                            np.concatenate([b.center_valid for b in batches]))
    groups = core.exclusion_group_ids(s['donors'],s['known_source_groups'])
    assert len(s['donors']) == 50 and len(set(groups.values())) == 50
    assert not ({p['image_id'] for p in points}&set(groups))

    def donors():
        for j,row in enumerate(sorted(s['donors'],key=lambda r:r['image_id'])):
            tok = core.describe_tokens(load(row,a.normal_export))
            if j % 10 == 0:
                print('donor progress',j,'elapsed',round(time.monotonic()-start,1),flush=True)
            yield core.DonorImage(row['image_id'],groups[row['image_id']],tok)

    results = {}
    for arm,mode in [('ContextNormal','context'),('CenterNormal','center')]:
        print('Starting',arm,flush=True)
        r = core.search_two(batch,donors,mode=mode,q_chunk=32)
        assert r.valid.all()
        results[arm] = r.to_dict()
    # Separate FP64 dot products for every returned donor, using cached normalized H.
    # This checks recorded pairing/distance; it does not independently repeat the NN search.
    drows = {r['image_id']:r for r in s['donors']}
    maximum_error = 0.
    for arm,result in results.items():
        for i,ds in enumerate(result['donors']):
            for d in ds:
                cell = [d['tile'],d['row'],d['col']]
                assert cell == [d['center_tile'],d['center_row'],d['center_col']]
                h = load(drows[d['image_id']],a.normal_export)
                t,r,c = cell
                ring=[]
                for sector in core.SECTORS:
                    # Producer averages in FP32, then normalizes in FP64.
                    v=h[t,[r+y for y,x in sector],[c+x for y,x in sector]].mean(axis=0,dtype=np.float32).astype(np.float64)
                    ring.append(v/np.linalg.norm(v))
                ctx=np.concatenate(ring)/2
                ctr=h[t,r,c].astype(np.float64)
                for x,y,record in [(batch.context[i].astype(np.float64),ctx,d['d_ctx']),
                                   (batch.center[i].astype(np.float64),ctr,d['d_ctr'])]:
                    error=abs(max(0.,1.-float(x@y))-record)
                    assert error < 2e-5
                    maximum_error=max(maximum_error,error)
    result = dict(points=[{k:v for k,v in p.items() if k!='metadata'} for p in points], results=results)
    (a.output/'matches.json').write_text(json.dumps(result,indent=2)+'\n')
    receipt = dict(status='CPU_MATCH_COMPLETE', wall_seconds=time.monotonic()-start,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                   new_encoder_forwards=0, gpu_used=False, selected_points=len(points), donor_images=50,
                   feature_files_checked=len(checked), feature_hashes=checked, GT_mask_hashes=masks,
                   original_thresholds_changed=False, all_16_query_RGB_and_64_view_hashes_verified=True,
                   selected_donor_FP64_distance_max_error=maximum_error,
                   core_sha256=sha(a.core), selection_sha256=sha(a.selection), runner_sha256=sha(__file__),
                   matches_sha256=sha(a.output/'matches.json'), points_sha256=sha(a.output/'points.json'),
                   thread_settings={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    assert receipt['peak_rss_bytes'] <= 2*1024**3, 'Resource envelope exceeded'
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Complete',round(receipt['wall_seconds'],1),'seconds; distances sealed, not printed.',flush=True)


if __name__ == '__main__':
    main()
