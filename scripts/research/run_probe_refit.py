"""Freeze and execute the bounded CPU grouped-refit validation on saved measurements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import signal
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
P=ROOT/'research/outputs/probe_refit_v1'


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')

def source_files():return ['research/outputs/probe_refit_v1/protocol.json','research/outputs/probe_refit_v1/protocol.md','research/diagnostics/probe_refit.py','scripts/research/run_probe_refit.py']


def load_records(input_root,cfg):
    manifest=read(input_root/'manifest.json')
    assert sha(input_root/'inference/artifacts.json')==cfg['original_artifacts_manifest_sha256'],'Original artifact manifest changed'
    historical=read(input_root/'inference/artifacts.json')
    assert sha(input_root/'manifest.json')==cfg['original_manifest_sha256']
    hashes={'manifest.json':sha(input_root/'manifest.json')}
    records={c:[] for c in cfg['classes']}
    for s in manifest['samples']:
        rel='inference/'+hashlib.sha256(s['image'].encode()).hexdigest()[:20]+'.json'
        assert sha(input_root/rel)==historical[Path(rel).name],'Original measurement changed'
        row=read(input_root/rel)
        assert row['sha256']==s['sha256'] and row['original_role']=='train'
        assert row['image']==s['image'] and row['complete'] and row['class_name'] in records
        hashes[rel]=sha(input_root/rel);records[row['class_name']].append(row)
    for c in records:
        records[c].sort(key=lambda r:r['image'])
        assert len(records[c])==24 and len({r['image'] for r in records[c]})==24
    assert len(hashes)==97
    return records,hashes


def prepare(args,cfg):
    from research.diagnostics.probe_refit import group_folds
    assert not args.output.exists(),'Fresh output required'
    records,hashes=load_records(args.input,cfg)
    splits={}
    for c in cfg['classes']:
        names=[r['image'] for r in records[c]];splits[c]={}
        for seed in cfg['seeds']:
            outer=group_folds(names,seed,4,cfg['outer_salt'])
            inner={}
            for fold in range(4):
                train=[n for n in names if outer[n]!=fold]
                inner[str(fold)]=group_folds(train,seed,3,cfg['inner_salt']+'|'+c+'|'+str(fold))
                assert len(train)==18 and all(list(inner[str(fold)].values()).count(k)==6 for k in range(3))
            splits[c][str(seed)]=dict(outer=outer,inner=inner)
    save(args.output/'splits.json',splits)
    save(args.output/'inputs.json',dict(hashes=hashes,images={c:[r['image'] for r in rows] for c,rows in records.items()},
        old_roles='Previously exposed fit/screen now pooled for grouped development reanalysis; never renamed fresh confirmation.'))
    save(args.output/'preflight.json',dict(status='CPU_READY',sources=96,encoder_forwards=0,expected_ridge_fits=4320,
        expected_predictions=82944,splits_sha256=sha(args.output/'splits.json'),inputs_sha256=sha(args.output/'inputs.json')))
    print(json.dumps(read(args.output/'preflight.json')),flush=True)


def execute(args,cfg):
    import numpy as np
    import fcntl
    from research.diagnostics.probe_refit import build_arrays,design,fit_ridge,tune_lambda,summarize,RECIPES,ARMS,MODES
    seal=read(P/'freeze.json')
    for rel,h in seal['sources'].items():assert sha(ROOT/rel)==h,rel
    for name,h in seal['prepared'].items():assert sha(args.output/name)==h,name
    records,hashes=load_records(args.input,cfg);assert hashes==read(args.output/'inputs.json')['hashes']
    lock=(args.output/'job.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (args.output/'attempt.json').exists(),'No automatic retry or overwrite'
    save(args.output/'attempt.json',dict(status='STARTED',encoder_forwards=0,started_unix=time.time(),freeze_sha256=sha(P/'freeze.json')))
    start=time.monotonic();count=0
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(RuntimeError("CPU_WALL_CAP")))
    signal.alarm(cfg["wall_seconds"])
    def fitted(x,y,z,penalty,return_state=False):
        nonlocal count
        if count>=cfg['ridge_fit_cap'] or time.monotonic()-start>cfg['wall_seconds']:raise RuntimeError('CPU_BUDGET_CAP')
        count+=1
        result=fit_ridge(x,y,z,penalty,return_state=return_state)
        if not np.isfinite(result[0] if return_state else result).all():raise RuntimeError('NONFINITE_PREDICTION')
        return result
    predictions=np.full((4,3,2,3,3,2,24,8),np.nan)
    targets=np.empty((4,2,24,8));fitting=[];splits=read(args.output/'splits.json')
    try:
        for ci,c in enumerate(cfg['classes']):
            names=np.array([r['image'] for r in records[c]])
            x,pp,ss,y=build_arrays(records[c],cfg['strengths'],cfg['shuffle_salt']);targets[ci]=y
            for ri,seed in enumerate(cfg['seeds']):
                split=splits[c][str(seed)];outer=np.array([split['outer'][n] for n in names])
                for fold in range(4):
                    ti=np.flatnonzero(outer!=fold);vi=np.flatnonzero(outer==fold)
                    assert set(names[ti]).isdisjoint(names[vi])
                    groups=np.repeat(names[ti],8);inner=split['inner'][str(fold)]
                    for family in range(2):
                        for recipeidx,recipe in enumerate(RECIPES):
                            for armidx,arm in enumerate(ARMS):
                                full=design(x[family],pp,ss,recipe,arm);train=full[ti].reshape(-1,full.shape[-1]);yy=y[family,ti].reshape(-1)
                                penalty=.1;validation=None
                                if recipe=='dedup_nested':penalty,validation=tune_lambda(train,yy,groups,inner,cfg['lambda_grid'],fit=fitted)
                                test=np.concatenate([full[vi].reshape(-1,full.shape[-1]),design(x[1-family],pp,ss,recipe,arm)[vi].reshape(-1,full.shape[-1])])
                                yh,state=fitted(train,yy,test,penalty,return_state=True)
                                yh=yh.reshape(2,6,8)
                                for mo in range(2):predictions[ci,ri,family,recipeidx,armidx,mo,vi,:]=yh[mo]
                                fitting.append(dict(class_name=c,seed=seed,fold=fold,train_operator=['shift','flip'][family],recipe=recipe,arm=arm,
                                    penalty=penalty,inner_mae=validation,model_state=state,fit_sources=names[ti].tolist(),evaluation_sources=names[vi].tolist()))
                print(json.dumps(dict(class_name=c,seed=seed,ridge_fits=count,encoder_forwards=0)),flush=True)
        assert count==cfg['ridge_fit_cap']==4320 and np.isfinite(predictions).all()
        assert predictions.size==82944 and len(fitting)==864
        _,after=load_records(args.input,cfg);assert hashes==after,'Input changed'
        for rel,h in seal['sources'].items():assert sha(ROOT/rel)==h,'Source changed'
        result=summarize(predictions,targets,cfg['classes'],cfg['seeds'])
        np.savez_compressed(args.output/'predictions.npz',predictions=predictions,targets=targets)
        save(args.output/'fits.json',fitting);save(args.output/'results.json',result)
        assert time.monotonic()-start<=cfg['wall_seconds'],'CPU_WALL_CAP'
        save(args.output/'receipt.json',dict(execution_commit=(ROOT/'RUN_COMMIT').read_text().strip(),status='CPU_COMPLETE',encoder_forwards=0,ridge_fits=count,predictions=predictions.size,seconds=time.monotonic()-start,
            numpy=np.__version__,frozen_inputs_unchanged=True,freeze_sha256=sha(P/'freeze.json'),
            outputs_sha256={name:sha(args.output/name) for name in ['fits.json','results.json','predictions.npz']},
            array_axes=['class','split_repeat','train_operator','recipe','arm','evaluation_mode','source','anchor_strength']))
        signal.alarm(0)
        print(json.dumps(result),flush=True)
    except BaseException as e:
        save(args.output/'failure.json',dict(status='STOP_ENGINEERING',error=repr(e),ridge_fits=count,encoder_forwards=0))
        raise
    finally:
        signal.alarm(0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','execute']);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();globals()[a.stage](a,read(P/'protocol.json'))
