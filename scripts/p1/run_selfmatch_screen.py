"""Fixed same-image nonlocal nearest-neighbour diagnostic with matched random control."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ANGLES=(0,45,90,135,180,225,270,315)
ARMS=('global_1nn','self_nonlocal','self_random','max_nonlocal','max_random')
PROTOCOL=ROOT/'research/outputs/selfmatch_screen_v1/protocol.json'


def self_masks(grid, ids, salt):
    import numpy as np
    ids=np.asarray(ids,dtype=np.int64)
    if len(ids)<9 or len(np.unique(ids))!=len(ids): raise ValueError('INVALID_KEPT_CELL_IDS')
    y,x=np.divmod(ids,grid[1])
    nonlocal_mask=np.maximum(np.abs(y[:,None]-y[None,:]),np.abs(x[:,None]-x[None,:]))>4
    counts=nonlocal_mask.sum(axis=1)
    if np.min(counts)<8: raise ValueError('INSUFFICIENT_NONLOCAL_CANDIDATES')
    random=np.random.default_rng(int(hashlib.sha256(salt.encode()).hexdigest()[:16],16)).random((len(ids),len(ids)))
    np.fill_diagonal(random,np.inf)
    order=np.argsort(random,axis=1)
    random_mask=np.zeros_like(nonlocal_mask)
    for i in range(len(ids)): random_mask[i,order[i,:int(counts[i])]]=True
    if np.any(np.diag(nonlocal_mask)) or np.any(np.diag(random_mask)) or not np.array_equal(random_mask.sum(axis=1),counts):
        raise ValueError('SELF_EXCLUSION_OR_MATCHED_COUNT_FAILURE')
    return nonlocal_mask,random_mask,counts


def selfcheck():
    import numpy as np
    grid=(13,13); ids=np.arange(169); a,b,counts=self_masks(grid,ids,'fixture')
    for i in (0,17,84,168):
        yi,xi=divmod(int(ids[i]),grid[1])
        expected=np.array([max(abs(yi-divmod(int(j),grid[1])[0]),abs(xi-divmod(int(j),grid[1])[1]))>4 for j in ids])
        assert np.array_equal(a[i],expected) and b[i].sum()==expected.sum() and not b[i,i]
    c,d,_=self_masks(grid,ids,'fixture')
    assert np.array_equal(a,c) and np.array_equal(b,d) and np.min(counts)>=8
    try: self_masks((3,3),np.arange(9),'sparse')
    except ValueError as exc: assert str(exc)=='INSUFFICIENT_NONLOCAL_CANDIDATES'
    else: raise AssertionError('EXPECTED_SPARSE_FAILURE')
    print('SELF_CHECK_PASS')


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--selfcheck',action='store_true'); mode.add_argument('--preflight',action='store_true'); mode.add_argument('--execute-gpu',action='store_true')
    parser.add_argument('--output',type=Path); args=parser.parse_args()
    if args.selfcheck: selfcheck(); return
    protocol=json.loads(PROTOCOL.read_text())
    if protocol['status']!='FROZEN_READY_TO_RUN' or protocol['runner_sha256']!=sha256(__file__): raise SystemExit('PROTOCOL_OR_RUNNER_MISMATCH')
    for name,expected in protocol['input_sha256'].items():
        if sha256(ROOT/name)!=expected: raise SystemExit(f'INPUT_HASH_MISMATCH:{name}')
    verify_transferred_pins(); selection=verify_selection(); config=json.loads(CONFIG.read_text())
    if args.preflight:
        print(json.dumps({'status':'PASS','forwards':0,'samples':len(selection['samples']),'protocol_sha256':sha256(PROTOCOL)},indent=2)); return
    if not args.output or ROOT/'runs' not in args.output.resolve().parents or args.output.exists(): raise SystemExit('A NEW output directory below runs/ is required')
    output=args.output.resolve(); output.mkdir(parents=True); os.environ['XFORMERS_DISABLED']='1'
    import cv2
    import faiss
    import numpy as np
    import torch
    from PIL import Image
    from trace_core import normalize_features,nearest,official_image_score,geometry,query_mask_occupancy
    if not torch.cuda.is_available(): raise RuntimeError('CUDA_REQUIRED')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2); faiss.omp_set_num_threads(4)
    start=time.monotonic(); count=0; scores=[]; ref_parity=[]; self_parity=[]; candidates=[]
    model=load_frozen_model('cuda:0',config)
    from src.utils import rotate_image
    save_json(output/'run_config.json',{'protocol_sha256':sha256(PROTOCOL),'selection_sha256':sha256(OUT/'selection_manifest.json'),
             'config':config,'gpu_name':torch.cuda.get_device_name(0),'training_updates':0})
    def extract(path,angle):
        nonlocal count
        if count>=protocol['max_forwards'] or time.monotonic()-start>protocol['wall_seconds_cap']: raise RuntimeError('FROZEN_BUDGET_REACHED')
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
            cache={(ref,a):extract(ref,a)[0] for ref in refs for a in ANGLES}; banks={}
            for seed in config['reference_seeds']:
                refset=spec['references'][str(seed)]['4']
                if len(refset)!=4 or len(set(refset))!=4: raise ValueError('REFERENCE_COUNT_FAIL')
                cpu=normalize_features(np.concatenate([cache[(ref,a)] for ref in refset for a in ANGLES]))
                gpu=torch.from_numpy(cpu).to('cuda:0'); banks[seed]=(cpu,gpu,torch.sum(gpu*gpu,dim=1))
            queries=spec['queries']['normal']+spec['queries']['anomaly']
            for pos,path in enumerate(queries+spec['calibration']):
                feat,geo=extract(path,0); np.random.seed(config['pca_random_state'])
                keep=model.compute_background_mask(feat,tuple(geo['grid_hw']),threshold=10,masking_type=True).ravel().astype(bool)
                q=normalize_features(feat); ids=np.flatnonzero(keep); qkeep=q[ids]
                nonlocal_mask,random_mask,counts=self_masks(tuple(geo['grid_hw']),ids,f'selfmatch-v1|{cls}|{path}')
                tk=torch.from_numpy(qkeep).to('cuda:0'); norms=torch.sum(tk*tk,dim=1,keepdim=True)
                matrix=torch.clamp_min(norms+norms.T-2*torch.mm(tk,tk.T),0)*.5
                d_self=torch.where(torch.from_numpy(nonlocal_mask).to('cuda:0'),matrix,torch.inf).min(dim=1).values.cpu().numpy()
                d_random=torch.where(torch.from_numpy(random_mask).to('cuda:0'),matrix,torch.inf).min(dim=1).values.cpu().numpy()
                if not np.isfinite(d_self).all() or not np.isfinite(d_random).all(): raise ValueError('SELF_DISTANCE_INVALID')
                if pos==0:
                    for index in np.linspace(0,len(ids)-1,8,dtype=int):
                        for label,mask,actual in (('nonlocal',nonlocal_mask,d_self),('random',random_mask,d_random)):
                            cpu_d,_=nearest(qkeep[mask[index]],qkeep[index:index+1]); error=abs(float(cpu_d[0])-float(actual[index]))
                            self_parity.append({'class':cls,'label':label,'query_cell':int(ids[index]),'candidate_count':int(counts[index]),'abs_error':error})
                            if error>protocol['distance_parity_abs_tolerance']: raise RuntimeError('SELF_FAISS_PARITY_FAIL')
                candidates.append({'class':cls,'image':path,'role':'calibration' if path in spec['calibration'] else 'development_query',
                    'kept_cells':len(ids),'min_candidates':int(counts.min()),'max_candidates':int(counts.max()),
                    'mean_candidates':float(counts.mean()),'mask_sha256':hashlib.sha256(nonlocal_mask.tobytes()).hexdigest(),
                    'random_mask_sha256':hashlib.sha256(random_mask.tobytes()).hexdigest()})
                token=hashlib.sha256(path.encode()).hexdigest()[:16]
                role='calibration' if path in spec['calibration'] else 'development_query'
                qt=torch.from_numpy(q).to('cuda:0'); qn=torch.sum(qt*qt,dim=1,keepdim=True)
                for seed in config['reference_seeds']:
                    cpu,gpu,norms=banks[seed]; ref,idx=nearest_gpu(gpu,norms,qt,qn,torch)
                    if pos==0:
                        ref_d,ref_idx=nearest(cpu,q); error=float(np.max(np.abs(ref_d-ref)))
                        ref_parity.append({'class':cls,'seed':seed,'max_abs':error,'index_disagreements':int(np.sum(ref_idx!=idx))})
                        if error>protocol['distance_parity_abs_tolerance']: raise RuntimeError('REFERENCE_FAISS_PARITY_FAIL')
                    local=np.zeros_like(ref); random=np.zeros_like(ref); local[ids]=d_self; random[ids]=d_random
                    maps={'global_1nn':np.where(keep,ref,0),'self_nonlocal':local,'self_random':random,
                          'max_nonlocal':np.where(keep,np.maximum(ref,local),0),'max_random':np.where(keep,np.maximum(ref,random),0)}
                    for arm in ARMS:
                        scores.append({'image':path,'class_name':cls,'seed':seed,'k':4,'arm':arm,'role':role,
                                       'score':official_image_score(maps[arm],keep)})
                    if role=='development_query' and path in spec['queries']['anomaly']:
                        folder=output/cls/f'seed{seed}'/'k4'; folder.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(folder/f'{token}.npz',**maps)
                if role=='development_query' and path in spec['queries']['anomaly']: save_json(output/f'geometry_{token}.json',geo)
                if (pos+1)%16==0: print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}',flush=True)
        save_json(output/'scores.json',scores); save_json(output/'candidates.json',candidates)
        save_json(output/'scoring_seal.json',{'scores_sha256':sha256(output/'scores.json'),'forwards':count,'gt_masks_read_before_seal':False})
        for row in selection['samples']:
            if row['role']!='development_query' or row['label']!='anomaly' or not row['mask']: continue
            token=hashlib.sha256(row['image'].encode()).hexdigest()[:16]
            geo=json.loads((output/f'geometry_{token}.json').read_text())
            mask=cv2.imread(str(ROOT/'data/visa_p1/raw'/row['mask']),cv2.IMREAD_GRAYSCALE)
            if mask is None: raise ValueError('GT_MASK_READ_FAIL')
            np.savez_compressed(output/f'gt_{token}.npz',occupancy=query_mask_occupancy(mask,geo['resized_hw'],geo['grid_hw']))
        save_json(output/'parity.json',{'reference_checks':ref_parity,'self_checks':self_parity})
        save_json(output/'completion.json',{'status':'SCORES_AND_GT_ANALYSIS_INPUTS_COMPLETE','forward_images':count,
                  'score_rows':len(scores),'candidate_groups':len(candidates),'elapsed_seconds':time.monotonic()-start,
                  'reference_checks':len(ref_parity),'self_checks':len(self_parity),'training_updates':0})
    except Exception as exc:
        save_json(output/'failure.json',{'status':'FAILED_OR_BUDGET_STOP','error':str(exc),'forward_images':count,
                  'elapsed_seconds':time.monotonic()-start})
        raise


if __name__=='__main__': main()
