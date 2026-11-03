"""Frozen K4 local score contrast screen with global and shuffled controls."""
import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
ARMS = ('global_1nn', 'global_median', 'local_ring', 'shuffled_ring')
PROTOCOL = ROOT / 'research/outputs/local_contrast_screen_v1/protocol.json'


def contrast_maps(distance, keep, grid, salt):
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view
    d = np.asarray(distance, dtype=np.float32).reshape(grid)
    mask = np.asarray(keep, dtype=bool).reshape(grid)
    if not mask.any() or not np.isfinite(d).all():
        raise ValueError('EMPTY_MASK_OR_NONFINITE_DISTANCE')
    global_median = float(np.median(d[mask]))
    shuffled = d.copy()
    rng = np.random.default_rng(int(hashlib.sha256(salt.encode()).hexdigest()[:16],16))
    shuffled[mask] = rng.permutation(d[mask])
    if not np.array_equal(np.sort(d[mask]),np.sort(shuffled[mask])):
        raise ValueError('SHUFFLE_MULTISET_MISMATCH')
    ring = np.ones((9,9),dtype=bool)
    ring[3:6,3:6] = False
    def ring_median(values):
        padded = np.pad(np.where(mask, values, np.nan),4,constant_values=np.nan)
        windows = sliding_window_view(padded,(9,9))
        vals = np.where(ring,windows,np.nan)
        counts = np.isfinite(vals).sum(axis=(-2,-1))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
            med = np.nanmedian(vals,axis=(-2,-1))
        fallback = counts < 8
        med = np.where(fallback,global_median,med)
        if not np.isfinite(med).all(): raise ValueError('INVALID_LOCAL_MEDIAN')
        return med, int(np.count_nonzero(fallback & mask))
    local, fallback_local = ring_median(d)
    shuffled_local, fallback_shuffled = ring_median(shuffled)
    if fallback_local != fallback_shuffled: raise ValueError('SHUFFLED_MASK_CHANGED')
    maps = {'global_1nn':np.where(mask,d,0),
            'global_median':np.where(mask,np.maximum(d-global_median,0),0),
            'local_ring':np.where(mask,np.maximum(d-local,0),0),
            'shuffled_ring':np.where(mask,np.maximum(d-shuffled_local,0),0)}
    return {k:v.ravel() for k,v in maps.items()}, {'kept_cells':int(mask.sum()), 'fallback_cells':fallback_local}


def selfcheck():
    import numpy as np
    d=np.arange(121,dtype=np.float32).reshape(11,11); mask=np.ones_like(d,dtype=bool)
    maps,meta=contrast_maps(d.ravel(),mask.ravel(),d.shape,'synthetic')
    ring=[d[y,x] for y in range(1,10) for x in range(1,10) if abs(y-5)>1 or abs(x-5)>1]
    assert abs(maps['local_ring'].reshape(d.shape)[5,5]-max(0,float(d[5,5])-float(np.median(ring))))<1e-6
    sparse=np.zeros_like(mask); sparse[5,5]=True
    maps,meta=contrast_maps(d.ravel(),sparse.ravel(),d.shape,'sparse')
    assert meta['fallback_cells']==1 and maps['local_ring'][5*11+5]==0
    repeated,_=contrast_maps(d.ravel(),mask.ravel(),d.shape,'synthetic')
    assert np.array_equal(maps['global_1nn'],np.where(sparse,d,0).ravel())
    a,_=contrast_maps(d.ravel(),mask.ravel(),d.shape,'synthetic')
    assert np.array_equal(a['shuffled_ring'],repeated['shuffled_ring'])
    irregular=np.random.default_rng(7).random(d.shape)>.38
    actual,meta=contrast_maps(d.ravel(),irregular.ravel(),d.shape,'irregular')
    expected=np.zeros_like(d); fallback=0; glob=float(np.median(d[irregular]))
    for y,x in np.argwhere(irregular):
        neighbors=[d[yy,xx] for yy in range(max(0,y-4),min(11,y+5))
                   for xx in range(max(0,x-4),min(11,x+5))
                   if irregular[yy,xx] and (abs(yy-y)>1 or abs(xx-x)>1)]
        if len(neighbors)<8: fallback+=1
        med=float(np.median(neighbors)) if len(neighbors)>=8 else glob
        expected[y,x]=max(0,float(d[y,x])-med)
    assert np.allclose(actual['local_ring'].reshape(d.shape),expected,atol=1e-6)
    assert meta['fallback_cells']==fallback
    print('SELF_CHECK_PASS')


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--selfcheck',action='store_true')
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--execute-gpu',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.selfcheck:
        selfcheck(); return
    protocol=json.loads(PROTOCOL.read_text())
    if protocol['status']!='FROZEN_READY_TO_RUN' or protocol['runner_sha256']!=sha256(__file__):
        raise SystemExit('PROTOCOL_OR_RUNNER_MISMATCH')
    for name,expected in protocol['input_sha256'].items():
        if sha256(ROOT/name)!=expected: raise SystemExit(f'INPUT_HASH_MISMATCH:{name}')
    verify_transferred_pins(); selection=verify_selection(); config=json.loads(CONFIG.read_text())
    if args.preflight:
        print(json.dumps({'status':'PASS','forwards':0,'samples':len(selection['samples']),'protocol_sha256':sha256(PROTOCOL)},indent=2)); return
    if not args.output or ROOT/'runs' not in args.output.resolve().parents or args.output.exists():
        raise SystemExit('A NEW output directory below runs/ is required')
    output=args.output.resolve(); output.mkdir(parents=True)
    os.environ['XFORMERS_DISABLED']='1'
    import cv2
    import faiss
    import numpy as np
    import torch
    from PIL import Image
    from trace_core import normalize_features,nearest,official_image_score,geometry,query_mask_occupancy
    if not torch.cuda.is_available(): raise RuntimeError('CUDA_REQUIRED')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2); faiss.omp_set_num_threads(4)
    start=time.monotonic(); count=0; scores=[]; parity=[]; fallbacks=[]
    model=load_frozen_model('cuda:0',config)
    from src.utils import rotate_image
    save_json(output/'run_config.json',{'protocol_sha256':sha256(PROTOCOL),'selection_sha256':sha256(OUT/'selection_manifest.json'),
             'config':config,'gpu_name':torch.cuda.get_device_name(0),'training_updates':0})
    def extract(path,angle):
        nonlocal count
        if count>=protocol['max_forwards'] or time.monotonic()-start>protocol['wall_seconds_cap']:
            raise RuntimeError('FROZEN_BUDGET_REACHED')
        bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/path))
        if bgr is None: raise ValueError(f'IMAGE_READ_FAIL:{path}')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); image=rotate_image(rgb,angle) if angle else rgb
        tensor,grid=model.prepare_image(image); resized=model.transform.transforms[0](Image.fromarray(image))
        feat=model.extract_features(tensor); count+=1
        return feat,geometry((rgb.shape[1],rgb.shape[0]),(resized.height,resized.width),grid,angle)
    try:
        for cls in config['classes']:
            spec=selection['classes'][cls]
            refs=sorted({p for choices in spec['references'].values() for p in choices['4']})
            cache={(ref,a):extract(ref,a)[0] for ref in refs for a in ANGLES}
            banks={}
            for seed in config['reference_seeds']:
                refset=spec['references'][str(seed)]['4']
                if len(refset)!=4 or len(set(refset))!=4: raise ValueError('REFERENCE_COUNT_FAIL')
                cpu=normalize_features(np.concatenate([cache[(ref,a)] for ref in refset for a in ANGLES]))
                gpu=torch.from_numpy(cpu).to('cuda:0'); banks[seed]=(cpu,gpu,torch.sum(gpu*gpu,dim=1))
            queries=spec['queries']['normal']+spec['queries']['anomaly']
            for pos,path in enumerate(queries+spec['calibration']):
                feat,geo=extract(path,0); np.random.seed(config['pca_random_state'])
                keep=model.compute_background_mask(feat,tuple(geo['grid_hw']),threshold=10,masking_type=True)
                q=normalize_features(feat); qt=torch.from_numpy(q).to('cuda:0'); qn=torch.sum(qt*qt,dim=1,keepdim=True)
                token=hashlib.sha256(path.encode()).hexdigest()[:16]
                role='calibration' if path in spec['calibration'] else 'development_query'
                for seed in config['reference_seeds']:
                    cpu,gpu,norms=banks[seed]; d,idx=nearest_gpu(gpu,norms,qt,qn,torch)
                    if pos==0:
                        ref_d,ref_idx=nearest(cpu,q); error=float(np.max(np.abs(ref_d-d)))
                        parity.append({'class':cls,'seed':seed,'k':4,'max_abs':error,'index_disagreements':int(np.sum(ref_idx!=idx))})
                        if error>protocol['distance_parity_abs_tolerance']: raise RuntimeError('GPU_FAISS_PARITY_FAIL')
                    salt=f'local-contrast-v1|{cls}|{seed}|{path}'
                    maps,meta=contrast_maps(d,keep,tuple(geo['grid_hw']),salt)
                    fallbacks.append({'class':cls,'seed':seed,'image':path,'role':role,**meta})
                    for arm in ARMS:
                        scores.append({'image':path,'class_name':cls,'seed':seed,'k':4,'arm':arm,'role':role,
                                       'score':official_image_score(maps[arm],keep)})
                    if role=='development_query' and path in spec['queries']['anomaly']:
                        folder=output/cls/f'seed{seed}'/'k4'; folder.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(folder/f'{token}.npz',**maps)
                if role=='development_query' and path in spec['queries']['anomaly']:
                    save_json(output/f'geometry_{token}.json',geo)
                if (pos+1)%16==0:
                    print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}',flush=True)
        save_json(output/'scores.json',scores); save_json(output/'fallbacks.json',fallbacks)
        save_json(output/'scoring_seal.json',{'scores_sha256':sha256(output/'scores.json'),'forwards':count,'gt_masks_read_before_seal':False})
        for row in selection['samples']:
            if row['role']!='development_query' or row['label']!='anomaly' or not row['mask']: continue
            token=hashlib.sha256(row['image'].encode()).hexdigest()[:16]
            geo=json.loads((output/f'geometry_{token}.json').read_text())
            mask=cv2.imread(str(ROOT/'data/visa_p1/raw'/row['mask']),cv2.IMREAD_GRAYSCALE)
            if mask is None: raise ValueError('GT_MASK_READ_FAIL')
            np.savez_compressed(output/f'gt_{token}.npz',occupancy=query_mask_occupancy(mask,geo['resized_hw'],geo['grid_hw']))
        save_json(output/'parity.json',{'distance_checks':parity})
        save_json(output/'completion.json',{'status':'SCORES_AND_GT_ANALYSIS_INPUTS_COMPLETE','forward_images':count,
                 'score_rows':len(scores),'fallback_groups':len(fallbacks),'elapsed_seconds':time.monotonic()-start,
                 'distance_checks':len(parity),'training_updates':0})
    except Exception as exc:
        save_json(output/'failure.json',{'status':'FAILED_OR_BUDGET_STOP','error':str(exc),'forward_images':count,
                 'elapsed_seconds':time.monotonic()-start})
        raise


if __name__=='__main__': main()
