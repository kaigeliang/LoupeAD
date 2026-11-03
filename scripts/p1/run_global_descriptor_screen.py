"""Fixed global CLS vs mean-patch descriptor development screen."""
import argparse
import json
import os
import time
from pathlib import Path
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ANGLES=(0,45,90,135,180,225,270,315)
ARMS=('patch_top1','cls_1nn','meanpatch_1nn')
PROTOCOL=ROOT/'research/outputs/global_descriptor_screen_v1/protocol.json'


def main():
    p=argparse.ArgumentParser(); mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true'); mode.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--output',type=Path); args=p.parse_args()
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
    from trace_core import normalize_features,nearest,official_image_score,geometry
    if not torch.cuda.is_available(): raise RuntimeError('CUDA_REQUIRED')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2); faiss.omp_set_num_threads(4)
    start=time.monotonic(); count=0; scores=[]; parity=[]; feature_parity=[]
    model=load_frozen_model('cuda:0',config)
    from src.utils import rotate_image
    save_json(output/'run_config.json',{'protocol_sha256':sha256(PROTOCOL),'selection_sha256':sha256(OUT/'selection_manifest.json'),
             'config':config,'gpu_name':torch.cuda.get_device_name(0),'training_updates':0})
    def extract(path,angle,check=False):
        nonlocal count
        if count+(2 if check else 1)>protocol['max_forwards'] or time.monotonic()-start>protocol['wall_seconds_cap']: raise RuntimeError('FROZEN_BUDGET_REACHED')
        bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/path))
        if bgr is None: raise ValueError(f'IMAGE_READ_FAIL:{path}')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); image=rotate_image(rgb,angle) if angle else rgb
        tensor,grid=model.prepare_image(image); resized=model.transform.transforms[0](Image.fromarray(image))
        with torch.inference_mode():
            patch,cls=model.model.get_intermediate_layers(tensor.unsqueeze(0).to('cuda:0'),n=1,return_class_token=True,norm=True)[0]
        count+=1; patch=patch.squeeze(0).cpu().numpy(); cls=cls.squeeze(0).cpu().numpy()
        if patch.ndim!=2 or cls.ndim!=1: raise ValueError('FEATURE_SHAPE_FAIL')
        if check:
            old=model.extract_features(tensor); count+=1; error=float(np.max(np.abs(patch-old)))
            feature_parity.append({'image':path,'max_abs':error})
            if error>protocol['feature_parity_abs_tolerance']: raise RuntimeError('PATCH_FEATURE_PARITY_FAIL')
        return {'patch':patch,'cls':cls[None,:],'meanpatch':patch.mean(axis=0,keepdims=True)},geometry((rgb.shape[1],rgb.shape[0]),(resized.height,resized.width),grid,angle)
    def gpu_bank(arr):
        cpu=normalize_features(np.concatenate(arr)); gpu=torch.from_numpy(cpu).to('cuda:0')
        return cpu,gpu,torch.sum(gpu*gpu,dim=1)
    try:
        for cls in config['classes']:
            spec=selection['classes'][cls]; refs=sorted({p for choices in spec['references'].values() for p in choices['4']})
            cache={(ref,a):extract(ref,a)[0] for ref in refs for a in ANGLES}; banks={}
            for seed in config['reference_seeds']:
                refset=spec['references'][str(seed)]['4']
                if len(refset)!=4 or len(set(refset))!=4: raise ValueError('REFERENCE_COUNT_FAIL')
                banks[seed]={name:gpu_bank([cache[(ref,a)][name] for ref in refset for a in ANGLES]) for name in ('patch','cls','meanpatch')}
                if len(banks[seed]['cls'][0])!=32 or len(banks[seed]['meanpatch'][0])!=32: raise ValueError('GLOBAL_BANK_COUNT_FAIL')
            queries=spec['queries']['normal']+spec['queries']['anomaly']
            for pos,path in enumerate(queries+spec['calibration']):
                feats,geo=extract(path,0,check=(pos==0)); np.random.seed(config['pca_random_state'])
                keep=model.compute_background_mask(feats['patch'],tuple(geo['grid_hw']),threshold=10,masking_type=True)
                role='calibration' if path in spec['calibration'] else 'development_query'
                qs={name:normalize_features(feats[name]) for name in ('patch','cls','meanpatch')}
                qt={name:torch.from_numpy(v).to('cuda:0') for name,v in qs.items()}
                qn={name:torch.sum(v*v,dim=1,keepdim=True) for name,v in qt.items()}
                for seed in config['reference_seeds']:
                    for arm,name in [('patch_top1','patch'),('cls_1nn','cls'),('meanpatch_1nn','meanpatch')]:
                        cpu,gpu,norms=banks[seed][name]; d,idx=nearest_gpu(gpu,norms,qt[name],qn[name],torch)
                        if pos==0:
                            expected,ref_idx=nearest(cpu,qs[name]); error=float(np.max(np.abs(expected-d)))
                            parity.append({'class':cls,'seed':seed,'arm':arm,'max_abs':error,'index_disagreements':int(np.sum(ref_idx!=idx))})
                            if error>protocol['distance_parity_abs_tolerance']: raise RuntimeError('GPU_FAISS_PARITY_FAIL')
                        score=official_image_score(d,keep) if name=='patch' else float(d[0])
                        scores.append({'image':path,'class_name':cls,'seed':seed,'k':4,'arm':arm,'role':role,'score':score})
                if (pos+1)%16==0: print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}',flush=True)
        save_json(output/'scores.json',scores)
        save_json(output/'scoring_seal.json',{'scores_sha256':sha256(output/'scores.json'),'forwards':count,
                  'development_gt_mask_files_hashed_during_preflight':True,'development_gt_masks_decoded_or_used_in_scoring':False})
        save_json(output/'parity.json',{'feature_checks':feature_parity,'distance_checks':parity})
        save_json(output/'completion.json',{'status':'SCORES_SEALED','forward_images':count,'score_rows':len(scores),
                  'elapsed_seconds':time.monotonic()-start,'feature_checks':len(feature_parity),'distance_checks':len(parity),'training_updates':0})
    except Exception as exc:
        save_json(output/'failure.json',{'status':'FAILED_OR_BUDGET_STOP','error':str(exc),'forward_images':count,'elapsed_seconds':time.monotonic()-start}); raise


if __name__=='__main__': main()
