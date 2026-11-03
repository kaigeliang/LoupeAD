"""Fixed relative-position reference screen with matched-cardinality random control."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ANGLES=(0,45,90,135,180,225,270,315)
ARMS=('rotation_full','identity_full','spatial','random_matched')
PROTOCOL=ROOT/'research/outputs/spatial_reference_screen_v1/protocol.json'


def candidate_masks(query_grid,query_ids,bank_coords,source_ids,salt):
    import numpy as np
    ids=np.asarray(query_ids,dtype=np.int64); coords=np.asarray(bank_coords,dtype=np.float64)
    source_ids=np.asarray(source_ids,dtype=np.int16); h,w=query_grid
    y,x=np.divmod(ids,w); q=np.column_stack(((y+.5)/h,(x+.5)/w))
    spatial=np.max(np.abs(q[:,None,:]-coords[None,:,:]),axis=2)<=.125
    counts=spatial.sum(axis=1)
    if not len(ids) or np.min(counts)<4: raise ValueError('INSUFFICIENT_POSITIONAL_CANDIDATES')
    for src in range(4):
        if np.any(spatial[:,source_ids==src].sum(axis=1)==0): raise ValueError('REFERENCE_SOURCE_NOT_COVERED')
    n=len(coords); perm=np.random.default_rng(int(hashlib.sha256(salt.encode()).hexdigest()[:16],16)).permutation(n)
    random=np.zeros_like(spatial)
    for i,k in enumerate(counts):
        offset=(i*104729)%n
        random[i,perm[(offset+np.arange(int(k)))%n]]=True
    if not np.array_equal(random.sum(axis=1),counts): raise ValueError('MATCHED_COUNT_FAILURE')
    return spatial,random,counts,perm


def selfcheck():
    import numpy as np
    grid=(4,4); yy,xx=np.indices(grid); base=np.column_stack(((yy.ravel()+.5)/4,(xx.ravel()+.5)/4))
    coords=np.tile(base,(4,1)); sources=np.repeat(np.arange(4),16); ids=np.arange(16)
    a,b,n,p=candidate_masks(grid,ids,coords,sources,'fixture')
    assert np.all(n==4) and np.all(a.sum(axis=1)==b.sum(axis=1)) and np.all(a.sum(axis=0)==1)
    c,d,n2,p2=candidate_masks(grid,ids,coords,sources,'fixture')
    assert np.array_equal(a,c) and np.array_equal(b,d) and np.array_equal(n,n2) and np.array_equal(p,p2)
    try: candidate_masks(grid,ids,coords,sources*0,'fixture')
    except ValueError as exc: assert str(exc)=='REFERENCE_SOURCE_NOT_COVERED'
    else: raise AssertionError('EXPECTED_SOURCE_COVERAGE_FAILURE')
    print('SELF_CHECK_PASS')


def main():
    parser=argparse.ArgumentParser(); mode=parser.add_mutually_exclusive_group(required=True)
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
    start=time.monotonic(); count=0; scores=[]; parity=[]; candidates=[]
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
            spec=selection['classes'][cls]; refs=sorted({p for choices in spec['references'].values() for p in choices['4']})
            cache={(ref,a):extract(ref,a) for ref in refs for a in ANGLES}; banks={}
            for seed in config['reference_seeds']:
                refset=spec['references'][str(seed)]['4']
                if len(refset)!=4 or len(set(refset))!=4: raise ValueError('REFERENCE_COUNT_FAIL')
                all_feats=normalize_features(np.concatenate([cache[(ref,a)][0] for ref in refset for a in ANGLES]))
                id_feats=normalize_features(np.concatenate([cache[(ref,0)][0] for ref in refset]))
                coord_parts=[]; sources=[]
                for i,ref in enumerate(refset):
                    h,w=cache[(ref,0)][1]['grid_hw']; yy,xx=np.indices((h,w))
                    coord_parts.append(np.column_stack(((yy.ravel()+.5)/h,(xx.ravel()+.5)/w)))
                    sources.extend([i]*(h*w))
                coords=np.concatenate(coord_parts); sources=np.asarray(sources,dtype=np.int16)
                if len(coords)!=len(id_feats): raise ValueError('BANK_GEOMETRY_MISMATCH')
                ga=torch.from_numpy(all_feats).to('cuda:0'); gi=torch.from_numpy(id_feats).to('cuda:0')
                banks[seed]=(all_feats,ga,torch.sum(ga*ga,dim=1),id_feats,gi,torch.sum(gi*gi,dim=1),coords,sources)
            queries=spec['queries']['normal']+spec['queries']['anomaly']
            for pos,path in enumerate(queries+spec['calibration']):
                feat,geo=extract(path,0); np.random.seed(config['pca_random_state'])
                keep=model.compute_background_mask(feat,tuple(geo['grid_hw']),threshold=10,masking_type=True).ravel().astype(bool)
                q=normalize_features(feat); ids=np.flatnonzero(keep)
                if len(ids)<8: raise ValueError('INSUFFICIENT_KEPT_CELLS')
                qt=torch.from_numpy(q).to('cuda:0'); qn=torch.sum(qt*qt,dim=1,keepdim=True); qk=qt[torch.from_numpy(ids).to('cuda:0')]
                token=hashlib.sha256(path.encode()).hexdigest()[:16]; role='calibration' if path in spec['calibration'] else 'development_query'
                for seed in config['reference_seeds']:
                    ca,ga,na,ci,gi,ni,coords,sources=banks[seed]
                    full,idxfull=nearest_gpu(ga,na,qt,qn,torch); ident,idxid=nearest_gpu(gi,ni,qt,qn,torch)
                    spatial_mask,random_mask,counts,perm=candidate_masks(tuple(geo['grid_hw']),ids,coords,sources,f'spatial-reference-v1|{cls}|{seed}|{path}')
                    qkn=torch.sum(qk*qk,dim=1,keepdim=True)
                    matrix=torch.clamp_min(qkn+ni.unsqueeze(0)-2*torch.mm(qk,gi.T),0)*.5
                    sp=torch.where(torch.from_numpy(spatial_mask).to('cuda:0'),matrix,torch.inf).min(dim=1).values.cpu().numpy()
                    rnd=torch.where(torch.from_numpy(random_mask).to('cuda:0'),matrix,torch.inf).min(dim=1).values.cpu().numpy()
                    if not np.isfinite(sp).all() or not np.isfinite(rnd).all(): raise ValueError('POSITIONAL_DISTANCE_INVALID')
                    if np.min(sp-ident[ids]) < -protocol['containment_abs_tolerance'] or np.min(rnd-ident[ids]) < -protocol['containment_abs_tolerance']:
                        raise RuntimeError('SUBSET_CONTAINMENT_FAIL')
                    if pos==0:
                        for label,bank,actual,idx in [('rotation_full',ca,full,idxfull),('identity_full',ci,ident,idxid)]:
                            ref_d,ref_idx=nearest(bank,q); err=float(np.max(np.abs(ref_d-actual)))
                            parity.append({'class':cls,'seed':seed,'label':label,'max_abs':err,'index_disagreements':int(np.sum(ref_idx!=idx))})
                            if err>protocol['distance_parity_abs_tolerance']: raise RuntimeError('FULL_FAISS_PARITY_FAIL')
                        for j in np.linspace(0,len(ids)-1,8,dtype=int):
                            for label,mask,actual in [('spatial',spatial_mask,sp),('random_matched',random_mask,rnd)]:
                                ref_d,_=nearest(ci[mask[j]],q[ids[j]:ids[j]+1]); err=abs(float(ref_d[0])-float(actual[j]))
                                parity.append({'class':cls,'seed':seed,'label':label,'query_cell':int(ids[j]),'max_abs':err,'candidate_count':int(counts[j])})
                                if err>protocol['distance_parity_abs_tolerance']: raise RuntimeError('SUBSET_FAISS_PARITY_FAIL')
                    spfull=np.zeros_like(ident); rndfull=np.zeros_like(ident); spfull[ids]=sp; rndfull[ids]=rnd
                    maps={'rotation_full':np.where(keep,full,0),'identity_full':np.where(keep,ident,0),'spatial':spfull,'random_matched':rndfull}
                    for arm in ARMS: scores.append({'image':path,'class_name':cls,'seed':seed,'k':4,'arm':arm,'role':role,'score':official_image_score(maps[arm],keep)})
                    candidates.append({'class':cls,'image':path,'seed':seed,'role':role,'kept_cells':len(ids),'bank_cells':len(ci),
                        'min_candidates':int(counts.min()),'max_candidates':int(counts.max()),'mean_candidates':float(counts.mean()),
                        'spatial_mask_sha256':hashlib.sha256(spatial_mask.tobytes()).hexdigest(),'random_mask_sha256':hashlib.sha256(random_mask.tobytes()).hexdigest(),
                        'permutation_sha256':hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest()})
                    if role=='development_query' and path in spec['queries']['anomaly']:
                        folder=output/cls/f'seed{seed}'/'k4'; folder.mkdir(parents=True,exist_ok=True); np.savez_compressed(folder/f'{token}.npz',**maps)
                if role=='development_query' and path in spec['queries']['anomaly']: save_json(output/f'geometry_{token}.json',geo)
                if (pos+1)%16==0: print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}',flush=True)
        save_json(output/'scores.json',scores); save_json(output/'candidates.json',candidates)
        save_json(output/'scoring_seal.json',{'scores_sha256':sha256(output/'scores.json'),'forwards':count,'gt_masks_read_before_seal':False})
        for row in selection['samples']:
            if row['role']!='development_query' or row['label']!='anomaly' or not row['mask']: continue
            token=hashlib.sha256(row['image'].encode()).hexdigest()[:16]; geo=json.loads((output/f'geometry_{token}.json').read_text())
            mask=cv2.imread(str(ROOT/'data/visa_p1/raw'/row['mask']),cv2.IMREAD_GRAYSCALE)
            if mask is None: raise ValueError('GT_MASK_READ_FAIL')
            np.savez_compressed(output/f'gt_{token}.npz',occupancy=query_mask_occupancy(mask,geo['resized_hw'],geo['grid_hw']))
        save_json(output/'parity.json',{'checks':parity})
        save_json(output/'completion.json',{'status':'SCORES_AND_GT_ANALYSIS_INPUTS_COMPLETE','forward_images':count,'score_rows':len(scores),
                 'candidate_groups':len(candidates),'elapsed_seconds':time.monotonic()-start,'parity_checks':len(parity),'training_updates':0})
    except Exception as exc:
        save_json(output/'failure.json',{'status':'FAILED_OR_BUDGET_STOP','error':str(exc),'forward_images':count,'elapsed_seconds':time.monotonic()-start}); raise


if __name__=='__main__': main()
