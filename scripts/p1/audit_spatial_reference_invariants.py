"""Reconstruct spatial candidate masks and baseline maps on saved anomaly grids."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True); p.add_argument('--baseline-run',type=Path,required=True)
    args=p.parse_args(); run=args.run.resolve(); old=args.baseline_run.resolve()
    records=json.loads((run/'scores.json').read_text()); meta=json.loads((run/'candidates.json').read_text())
    patches=json.loads((run/'analysis/patch_metrics.json').read_text())
    if len(records)!=2688 or len(meta)!=672 or len(patches)!=144: raise ValueError('INPUT_COUNT_MISMATCH')
    cby={(r['class'],r['image'],r['seed']):r for r in meta}
    if len(cby)!=672: raise ValueError('DUPLICATE_CANDIDATE_RECORD')
    scores=collections.defaultdict(dict)
    for r in records:
        key=(r['class_name'],r['image'],r['seed']); arm=r['arm']
        if arm in scores[key]: raise ValueError('DUPLICATE_SCORE')
        scores[key][arm]=r['score']
    for arms in scores.values():
        if len(arms)!=4 or arms['spatial']+2e-5<arms['identity_full'] or arms['random_matched']+2e-5<arms['identity_full']:
            raise ValueError('SCORE_SUBSET_MONOTONICITY_FAIL')
    digest=hashlib.sha256(); max_errors={'identity_full':0.,'rotation_full':0.}; checked=0
    def load(root,path):
        digest.update((str(root.name)+'/'+str(path.relative_to(root))).encode()+b'\0'+sha(path).encode()+b'\n')
        return np.load(path)
    for row in patches:
        cls,image,seed=row['class'],row['image'],row['seed']; token=hashlib.sha256(image.encode()).hexdigest()[:16]
        querymeta=json.loads((old/f'query_{token}.json').read_text()); h,w=querymeta['geometry']['grid_hw']
        folder=old/cls/f'seed{seed}'/'k4'; idfolder=folder/'A1_no_rotation'; rotfolder=folder/'A0_rotation'
        ref=load(old,idfolder/f'{token}.npz'); rot=load(old,rotfolder/f'{token}.npz'); new=load(run,run/cls/f'seed{seed}'/'k4'/f'{token}.npz')
        keep=ref['query_keep_mask'].ravel().astype(bool); ids=np.flatnonzero(keep); yy,xx=np.divmod(ids,w)
        qy=(yy+.5)/h; qx=(xx+.5)/w
        catalog=json.loads((idfolder/'bank_catalog.json').read_text())
        if len(catalog)!=4 or any(c['angle']!=0 for c in catalog): raise ValueError('IDENTITY_CATALOG_FAILURE')
        chunks=[]
        for item in catalog:
            rh,rw=item['geometry']['grid_hw']; ry,rx=np.indices((rh,rw))
            chunks.append((np.abs(qy[:,None]-(ry.ravel()+.5)/rh)<=.125)&(np.abs(qx[:,None]-(rx.ravel()+.5)/rw)<=.125))
        spatial=np.concatenate(chunks,axis=1); counts=spatial.sum(axis=1); n=spatial.shape[1]
        rng=np.random.default_rng(int(hashlib.sha256(f'spatial-reference-v1|{cls}|{seed}|{image}'.encode()).hexdigest()[:16],16))
        perm=rng.permutation(n); random=np.zeros_like(spatial)
        for i,k in enumerate(counts): random[i,perm[((i*104729)%n+np.arange(int(k)))%n]]=True
        info=cby[(cls,image,seed)]
        if (hashlib.sha256(spatial.tobytes()).hexdigest()!=info['spatial_mask_sha256'] or
            hashlib.sha256(random.tobytes()).hexdigest()!=info['random_mask_sha256'] or
            hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest()!=info['permutation_sha256'] or
            not np.array_equal(spatial.sum(1),random.sum(1))): raise ValueError('CANDIDATE_MASK_RECONSTRUCTION_FAIL')
        for arm,prior in [('identity_full',ref),('rotation_full',rot)]:
            expected=np.where(keep,prior['raw_pre_mask_distance'].ravel(),0)
            max_errors[arm]=max(max_errors[arm],float(np.max(np.abs(new[arm]-expected))))
        if np.min(new['spatial']-new['identity_full']) < -2e-5 or np.min(new['random_matched']-new['identity_full']) < -2e-5:
            raise ValueError('GRID_SUBSET_CONTAINMENT_FAIL')
        checked+=1
    if checked!=144 or max(max_errors.values())>2e-5: raise ValueError('BASELINE_MAP_MISMATCH')
    result={'status':'PASS','score_groups':len(scores),'reconstructed_anomaly_candidate_groups':checked,
            'max_baseline_map_abs_error':max_errors,'tolerance':2e-5,
            'read_file_digest_sha256':digest.hexdigest(),'auditor_sha256':sha(Path(__file__)),
            'scope':'Independently reconstructs candidate masks from saved identity query mask and bank geometry and checks baseline maps and subset invariants. Does not independently re-encode or recompute all subset distances; fixed-cell FAISS probes cover subset distances.'}
    dest=run/'analysis/invariant_audit.json'
    with dest.open('x') as f: json.dump(result,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
