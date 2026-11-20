"""Verify the RGB-to-map entry point against scored grids on paired real inputs."""
from pathlib import Path
import tempfile
import numpy as np
from predict import predict
from run import HERE,core,legacy

def reference_maps(grids, wh, keep, half):
    maps=[core.stitch(g,tuple(wh),keep) for g in grids]
    if half:
        maps=[.5*(h+core.stitch(g,tuple(wh),np.ones_like(keep))) for h,g in zip(maps,grids,strict=True)]
    return maps

def check(enc,policy):
    full_support=policy=="full"
    half_background=policy=="half"
    cls='candle'
    cm=core.read(legacy.MF)['classes'][cls]
    full={r['image']:r for r in core.read(legacy.BASE/'course_runtime/full_manifest.json')['samples']}
    names=[next(n for n in cm['test'] if full[n]['label']==label) for label in (0,1)]
    refs=cm['seeds']['0']['1']['references']
    archive=HERE/'visa'/enc
    if enc=='wrn_common': archive=HERE/'common_retrieval/visa/wrn'
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest=Path(tmp)/'pred'
        predict(enc,'equal_mean',[legacy.DATA/r for r in refs],[legacy.DATA/n for n in names],dest,full_support,half_background)
        result=core.read(dest/'predictions.json')['predictions']
        errors=[]
        for name,record in zip(names,result,strict=True):
            maps=[]
            if enc=='v3':
                for folder in [HERE.parent/'hicrop_dinov3_k1_20261119/main',HERE.parent/'hicrop_v3_layer_control_k1_20261119/main']:
                    idx=core.read(folder/cls/'complete.json'); path=folder/cls/(legacy.key(name)+'.npz')
                    assert idx['refs'][0]==refs and core.sha(path)==idx['hashes'][name]
                    with np.load(path) as z:
                        keep=np.ones_like(z['keep']) if full_support else z['keep']
                        grids=[z['crop'][0]]
                        maps.extend(reference_maps(grids, z['wh'], keep, half_background))
            else:
                idx=core.read(archive/cls/'complete.json'); path=archive/cls/(legacy.key(name)+'.npz')
                assert idx['refs']['0']['1']==refs and core.sha(path)==idx['hashes'][name]
                with np.load(path) as z:
                    keep=np.ones_like(z['keep']) if full_support else z['keep']
                    maps=reference_maps(z['grids'][0,0], z['wh'], keep, half_background)
            anchor=np.mean(maps,axis=0)
            tested=np.load(dest/record['map'])
            errors.append(float(np.abs(tested-anchor).max()))
            assert abs(record['image_score']-core.top(anchor))<2e-5
        assert max(errors)<2e-5
    return dict(encoder=enc,support=policy,ids=names,max_abs=max(errors))

if __name__=='__main__':
    results=[check(e,full) for e in ('v2','v3','wrn','wrn_common') for full in (('default',) if e=='wrn' else ('default','full','half'))]
    core.save(HERE/'predict_parity.json',dict(results=results,source=core.sha(HERE/'predict.py')))
    print(results)
