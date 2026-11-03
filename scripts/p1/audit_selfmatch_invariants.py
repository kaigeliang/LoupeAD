"""Reconstruct candidate masks and fusion invariants from saved development traces."""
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
    candidates=json.loads((run/'candidates.json').read_text()); records=json.loads((run/'scores.json').read_text())
    patches=json.loads((run/'analysis/patch_metrics.json').read_text())
    if len(candidates)!=224 or len(records)!=3360 or len(patches)!=144: raise ValueError('INPUT_COUNT_MISMATCH')
    cby={(r['class'],r['image']):r for r in candidates}
    images={(r['class'],r['image']) for r in patches}
    if len(cby)!=224 or len(images)!=48: raise ValueError('IDENTITY_COUNT_MISMATCH')
    scores=collections.defaultdict(dict)
    for r in records:
        key=(r['class_name'],r['image'],r['seed']); arm=r['arm']
        if arm in scores[key]: raise ValueError('DUPLICATE_SCORE')
        scores[key][arm]=r['score']
    if len(scores)!=672: raise ValueError('SCORE_GROUP_COUNT_MISMATCH')
    for key,arms in scores.items():
        if len(arms)!=5 or arms['max_nonlocal']+2e-6<max(arms['global_1nn'],arms['self_nonlocal']) or arms['max_random']+2e-6<max(arms['global_1nn'],arms['self_random']):
            raise ValueError('SCORE_FUSION_MONOTONICITY_FAILURE')
    byimage=collections.defaultdict(list)
    for (cls,image,seed),arms in scores.items(): byimage[(cls,image)].append((seed,arms))
    for groups in byimage.values():
        if len(groups)!=3 or len({g[1]['self_nonlocal'] for g in groups})!=1 or len({g[1]['self_random'] for g in groups})!=1:
            raise ValueError('SELF_SCORE_SHOULD_BE_SEED_INVARIANT')
    max_map_error=0.; mask_checks=0; map_checks=0; digest=hashlib.sha256()
    def load(root,path):
        digest.update((str(root.name)+'/'+str(path.relative_to(root))).encode()+b'\0'+sha(path).encode()+b'\n')
        return np.load(path)
    for cls,image in sorted(images):
        token=hashlib.sha256(image.encode()).hexdigest()[:16]
        meta=json.loads((old/f'query_{token}.json').read_text()); shape=tuple(meta['geometry']['grid_hw'])
        prior=load(old,old/cls/'seed17'/'k4'/'A0_rotation'/f'{token}.npz')
        keep=prior['query_keep_mask'].ravel().astype(bool); ids=np.flatnonzero(keep); y,x=np.divmod(ids,shape[1])
        local=np.maximum(abs(y[:,None]-y[None,:]),abs(x[:,None]-x[None,:]))>4
        counts=local.sum(axis=1)
        rng=np.random.default_rng(int(hashlib.sha256(f'selfmatch-v1|{cls}|{image}'.encode()).hexdigest()[:16],16))
        random=rng.random((len(ids),len(ids))); np.fill_diagonal(random,np.inf); order=np.argsort(random,axis=1)
        other=np.zeros_like(local)
        for i,n in enumerate(counts): other[i,order[i,:int(n)]]=True
        c=cby[(cls,image)]
        if hashlib.sha256(local.tobytes()).hexdigest()!=c['mask_sha256'] or hashlib.sha256(other.tobytes()).hexdigest()!=c['random_mask_sha256']:
            raise ValueError('CANDIDATE_MASK_HASH_MISMATCH')
        if not np.array_equal(local.sum(1),other.sum(1)) or local.diagonal().any() or other.diagonal().any():
            raise ValueError('SELF_EXCLUSION_OR_COUNT_FAIL')
        mask_checks+=1
        previous=None
        for seed in (17,29,43):
            m=load(run,run/cls/f'seed{seed}'/'k4'/f'{token}.npz')
            for target,arm in [('max_nonlocal','self_nonlocal'),('max_random','self_random')]:
                max_map_error=max(max_map_error,float(np.max(np.abs(m[target]-np.maximum(m['global_1nn'],m[arm])))))
            pair=(m['self_nonlocal'],m['self_random'])
            if previous is not None and any(not np.array_equal(a,b) for a,b in zip(pair,previous)):
                raise ValueError('SELF_MAP_SHOULD_BE_SEED_INVARIANT')
            previous=pair; map_checks+=1
    if max_map_error!=0 or mask_checks!=48 or map_checks!=144: raise ValueError('FUSION_MAP_MISMATCH')
    result={'status':'PASS','score_groups':len(scores),'candidate_masks_reconstructed':mask_checks,
            'anomaly_image_seed_maps':map_checks,'max_fusion_abs_error':max_map_error,
            'read_file_digest_sha256':digest.hexdigest(),'auditor_sha256':sha(Path(__file__)),
            'scope':'Reconstructs candidate masks from previously saved query masks and checks fusion maps/score invariants. Does not re-encode features or independently recompute self-distance maps; FAISS distance probes cover fixed cells only.'}
    dest=run/'analysis/invariant_audit.json'
    with dest.open('x') as f: json.dump(result,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
