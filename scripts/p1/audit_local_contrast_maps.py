"""Independent brute-force reconstruction of local contrast on saved anomaly grids."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--baseline-run',type=Path,required=True)
    args=p.parse_args(); run=args.run.resolve(); baseline=args.baseline_run.resolve()
    metrics=json.loads((run/'analysis/patch_metrics.json').read_text())
    fallback=json.loads((run/'fallbacks.json').read_text())
    fallback_by={(x['class'],x['image'],x['seed']):x for x in fallback}
    if len(metrics)!=144 or len(fallback_by)!=672: raise ValueError('INPUT_COUNT_MISMATCH')
    digest=hashlib.sha256(); errors={a:0. for a in ('global_1nn','global_median','local_ring','shuffled_ring')}
    reconstructed=0; fallback_checks=0
    def load(root,path):
        digest.update((str(root.name)+'/'+str(path.relative_to(root))).encode()+b'\0'+sha(path).encode()+b'\n')
        return np.load(path)
    for row in metrics:
        cls,image,seed=row['class'],row['image'],row['seed']
        token=hashlib.sha256(image.encode()).hexdigest()[:16]
        old=load(baseline,baseline/cls/f'seed{seed}'/'k4'/'A0_rotation'/f'{token}.npz')
        new=load(run,run/cls/f'seed{seed}'/'k4'/f'{token}.npz')
        meta=json.loads((baseline/f'query_{token}.json').read_text())
        shape=tuple(meta['geometry']['grid_hw']); d=old['raw_pre_mask_distance'].reshape(shape)
        keep=old['query_keep_mask'].reshape(shape).astype(bool)
        if not keep.any(): raise ValueError('EMPTY_MASK')
        med=float(np.median(d[keep])); shuffled=d.copy()
        salt=f'local-contrast-v1|{cls}|{seed}|{image}'
        rng=np.random.default_rng(int(hashlib.sha256(salt.encode()).hexdigest()[:16],16))
        shuffled[keep]=rng.permutation(d[keep])
        expected={'global_1nn':np.where(keep,d,0),'global_median':np.where(keep,np.maximum(d-med,0),0),
                  'local_ring':np.zeros(shape,dtype=np.float32),'shuffled_ring':np.zeros(shape,dtype=np.float32)}
        fallback_count=0
        height,width=shape
        for y,x in np.argwhere(keep):
            neighbors=[(yy,xx) for yy in range(max(0,y-4),min(height,y+5))
                       for xx in range(max(0,x-4),min(width,x+5))
                       if keep[yy,xx] and (abs(yy-y)>1 or abs(xx-x)>1)]
            if len(neighbors)<8: fallback_count+=1
            for arm,values in (('local_ring',d),('shuffled_ring',shuffled)):
                local=float(np.median([values[yy,xx] for yy,xx in neighbors])) if len(neighbors)>=8 else med
                expected[arm][y,x]=max(float(d[y,x])-local,0)
        info=fallback_by[(cls,image,seed)]
        if fallback_count!=info['fallback_cells'] or int(keep.sum())!=info['kept_cells']:
            raise ValueError('FALLBACK_RECONSTRUCTION_MISMATCH')
        fallback_checks+=1
        for arm in errors:
            actual=new[arm].reshape(shape)
            errors[arm]=max(errors[arm],float(np.max(np.abs(actual-expected[arm]))))
        reconstructed+=1
    if reconstructed!=144 or max(errors.values())>4e-5: raise ValueError(f'MAP_RECONSTRUCTION_FAIL:{errors}')
    receipt={'status':'PASS','anomaly_image_seed_grids':reconstructed,'fallback_checks':fallback_checks,
             'max_abs_by_arm':errors,'tolerance':4e-5,'read_file_digest_sha256':digest.hexdigest(),
             'auditor_sha256':sha(Path(__file__)),
             'scope':'Independent brute-force ring arithmetic over previously saved baseline anomaly grids and masks. Not independent preprocessing, GT reconstruction, normal-map audit, or a confirmation evaluation.'}
    dest=run/'analysis/independent_map_audit.json'
    with dest.open('x') as f: json.dump(receipt,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__': main()
