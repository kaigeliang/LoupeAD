"""Future stage-A prediction/seal dispatcher. Denied by the shipped contract.

No import-time data/weight use. The original implementation contract and CPU
snapshot remain immutable; a future explicit run contract activates operations.
"""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from scripts.crop_fusion import core as official
from . import runtime
from .core import ARMS,EvidenceHead
from .retrieval import SourceBank,retrieve,predict,independent_two_layer

BASE_ARMS=('AD_official','CropFusion_K','LoFusion_K','simple_independent_mid_deep_mean')
ALL_ARMS=BASE_ARMS+ARMS
NATIVE_ARMS=('AD_official','simple_independent_mid_deep_mean')+ARMS


def configure_execution(device):
    """Limit every numerical entrypoint without hiding an approved CUDA device."""
    os.environ['XFORMERS_DISABLED']='1'
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='6'
    import cv2
    import faiss
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(6);faiss.omp_set_num_threads(6);cv2.setNumThreads(1)
    limiter=threadpool_limits(limits=6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if str(device).startswith('cuda'):
        runtime.permission('GPU')
        import subprocess
        # Read-only shared-resource evidence before creating our CUDA context.
        snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu',
                                          '--format=csv,noheader'],text=True)
        processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory,process_name',
                                           '--format=csv,noheader'],text=True)
        torch.cuda.set_device(torch.device(device))
        runtime_snapshot=dict(gpus=snapshot,processes=processes,selected=str(device),
                              selected_name=torch.cuda.get_device_name(torch.device(device)),timing='shared')
    elif str(device)!='cpu':raise ValueError('Only explicit cpu or cuda device is supported')
    else:runtime_snapshot=dict(selected='cpu',timing='CPU; no GPU inspection/initialization')
    return limiter,runtime_snapshot


def feature_key(ds,image,angle=0):
    return hashlib.sha256(f'{ds}|{image}|{angle}|whole'.encode()).hexdigest()[:24]


@contextmanager
def execution_contract(path,operation):
    """Explicit serial configuration scope; never treats an implementation as GO."""
    path=Path(path).resolve()
    if path==runtime.CONTRACT.resolve():
        raise PermissionError('Use a separately authorized execution contract')
    base=runtime.read(runtime.CONTRACT);active=runtime.read(path)
    if (active.get('stage')!='AB016_STAGE_A' or not active.get('execution_permitted')
            or not active.get('authorization',{}).get('user_instruction')):
        raise PermissionError('No authorized stage-A execution contract')
    for field in ('implementation_sources','frozen_inputs'):
        for name,digest in base[field].items():
            if active.get(field,{}).get(name)!=digest:
                raise RuntimeError('Execution contract dropped a frozen binding')
    template_path=runtime.RESULT/'experiment_template.json'
    if active.get('template_sha256')!=runtime.sha(template_path):
        raise RuntimeError('Execution does not bind the reviewed experiment template')
    template=runtime.read(template_path)
    for name,digest in template['additional_implementation_sources'].items():
        if active.get('implementation_sources',{}).get(name)!=digest:
            raise RuntimeError('Unbound prediction/evaluation implementation')
    for name,digest in template['additional_frozen_inputs'].items():
        if active.get('frozen_inputs',{}).get(name)!=digest:
            raise RuntimeError('Execution omitted source/metric provenance binding')
    previous=runtime.CONTRACT
    # This workflow is serial. The explicit scope also applies to the existing
    # encoder/training/WorkflowBudget guards without rewriting their CPU snapshot.
    try:
        runtime.CONTRACT=path
        runtime.permission(operation)
        yield active
    finally:
        runtime.CONTRACT=previous


class TargetCache:
    def __init__(self,mid_manifest):
        inventory=runtime.read(runtime.ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json')
        self.entries={e['key']:e for e in inventory['entries']}
        self.mid_path=Path(mid_manifest);m=runtime.read(mid_manifest)
        expected=runtime.read(runtime.ROOT/'research/outputs/reference_difference_design_v1/architecture_protocol.json')
        if (m.get('status')!='QUALIFIED_TARGET_MID_CACHE' or m.get('layers')!=[5,11]
                or m.get('norm') is not True or m.get('weight_sha256')!=expected['provenance']['weight_expected_sha256']):
            raise ValueError('Full587 same-input layer5/layer11 qualification is required')
        self.mid={r['key']:r for r in m['records']}
        if len(self.mid)!=587 or len(m['records'])!=587 or self.mid.keys()!=self.entries.keys():
            raise ValueError('Mid cache does not cover the exact587 whole views')

    def load(self,ds,image,angle=0):
        key=feature_key(ds,image,angle);e=self.entries[key];mid=self.mid[key]
        if runtime.sha(e['path'])!=e['sha256']:raise RuntimeError('Whole feature changed')
        p=self.mid_path.parent/mid['file']
        if runtime.sha(p)!=mid['sha256']:raise RuntimeError('Mid feature changed')
        with np.load(e['path'],allow_pickle=False) as z:
            deep=z['features'].copy();grid=tuple(map(int,z['grid']))
        with np.load(p,allow_pickle=False) as z:
            if (str(z['input_sha256'])!=e['input_sha256'] or list(z['grid'])!=e['grid']
                    or z['mid'].shape!=deep.shape or z['deep'].shape!=deep.shape
                    or not np.isfinite(z['mid']).all() or not np.isfinite(z['deep']).all()
                    or float(np.abs(z['deep']-deep).max())>2e-5):
                raise RuntimeError('Mid/deep input, geometry or final-layer parity failed')
            middle=z['mid'].copy()
        return deep,middle,grid

    def verify_all(self):
        for key,e in self.entries.items():
            if runtime.sha(e['path'])!=e['sha256']:raise RuntimeError('Whole cache changed')
            m=self.mid[key]
            if runtime.sha(self.mid_path.parent/m['file'])!=m['sha256']:raise RuntimeError('Mid cache changed')


def predict_stage_a(training_root,mid_manifest,destination,budget,device='cpu'):
    import time
    c=runtime.permission('target_scoring')
    if budget is None:raise PermissionError('Shared workflow budget is required')
    training_root=Path(training_root);seal_path=training_root/'training_seal.json'
    if runtime.sha(seal_path)!=c.get('training_seal_sha256') or runtime.sha(mid_manifest)!=c.get('mid_manifest_sha256'):
        raise RuntimeError('Selected training/mid identities not frozen in run contract')
    sealed=runtime.read(seal_path)
    records=sealed.get('records',[])
    if (sealed.get('status')!='TRAINING_SEALED_LAST2000_ONLY' or sealed.get('updates')!=16000
            or len(records)!=8 or {r['arm'] for r in records}!=set(ARMS)
            or sealed.get('manifest_sha256')!=c.get('auxiliary_manifest_sha256')):
        raise ValueError('All eight frozen last2000 heads required')
    heads={};checkpoints=[]
    for row in records:
        p=training_root/row['checkpoint']
        if row['updates']!=2000 or runtime.sha(p)!=row['sha256']:raise RuntimeError('Checkpoint changed')
        ck=torch.load(p,map_location='cpu',weights_only=True)
        if (ck['arm']!=row['arm'] or ck['updates']!=2000
                or ck['manifest_sha256']!=sealed['manifest_sha256']):raise RuntimeError('Checkpoint role mismatch')
        head=EvidenceHead(row['arm']);head.load_state_dict(ck['state_dict'],strict=True)
        heads[row['arm']]=head.to(device).eval().requires_grad_(False)
        checkpoints.append(dict(arm=row['arm'],sha256=row['sha256'],file=str(p)))
    cache=TargetCache(mid_manifest);cache.verify_all()
    scope=runtime.read(runtime.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json')['scope']
    old=Path(next(iter(cache.entries.values()))['path']).parent.parent
    source_contract=runtime.read(runtime.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json')
    for rel,digest in source_contract['baseline_receipts'].items():
        if runtime.sha(old/rel)!=digest:raise RuntimeError('Original baseline receipt mismatch')
    oldseal=runtime.read(old/'score_seal.json')
    for rel,digest in oldseal['files'].items():
        budget.check()
        if runtime.sha(old/rel)!=digest:raise RuntimeError('Original baseline seal mismatch')
    oldrows={(r['dataset'],r['image']):r for r in runtime.read(old/'scores.json')}
    oldmaps={(r['dataset'],r['image']):r for r in runtime.read(old/'maps.json')}
    out=runtime.fresh_output(destination);(out/'grids').mkdir()
    rows=[];grids=[];taus={};all_banks=[];timings=[]
    # Construct references once; no GT/mask file is accessed by this dispatcher.
    for sc in scope:
        deep_sources=[];middle_views=[]
        for image in sorted(sc['reference']):
            views=[]
            for angle in range(0,360,45):
                d,m,g=cache.load(sc['dataset'],image,angle)
                views.append((angle,d,g));middle_views.append(m)
            deep_sources.append(SourceBank(image,views))
        all_banks.append((sc,deep_sources,official.bank(middle_views)))
    # All classes calibrate first, then hashes are frozen before any test output.
    for role in ('calibration','test'):
        for sc,sources,mid_index in all_banks:
            ck=sc['dataset']+'/'+sc['class_name'];ds=sc['dataset']
            for image in sc[role]:
                budget.check()
                d,m,g=cache.load(ds,image)
                keep=official.keep_mask(d,g,sc['official_query_masking'])
                started=time.perf_counter();match=retrieve(d,g,keep,sources)
                retrieval_seconds=time.perf_counter()-started
                started=time.perf_counter();mid=official.distances(mid_index,m,g,keep)
                mid_seconds=time.perf_counter()-started;head_seconds={}
                arrays=dict(AD_official=match.base,
                            simple_independent_mid_deep_mean=independent_two_layer(match.base,mid),keep=keep)
                oldrow=oldrows[ds,image]
                scores={a:oldrow['scores'][a] for a in BASE_ARMS[:3]}
                if abs(official.top1(match.base)-scores['AD_official'])>2e-5:
                    raise RuntimeError('Original native score mismatch')
                scores['simple_independent_mid_deep_mean']=official.top1(arrays['simple_independent_mid_deep_mean'])
                for arm,head in heads.items():
                    if str(device).startswith('cuda'):torch.cuda.synchronize(torch.device(device))
                    started=time.perf_counter()
                    arrays[arm],arrays[arm+'_logit']=predict(head,match,device=device,check=budget.check)
                    if str(device).startswith('cuda'):torch.cuda.synchronize(torch.device(device))
                    head_seconds[arm]=time.perf_counter()-started
                    budget.check()
                    scores[arm]=official.top1(arrays[arm])
                timings.append(dict(dataset=ds,image=image,role=role,grid=list(g),
                    full_and_auxiliary_retrieval_seconds=retrieval_seconds,mid_NN_seconds=mid_seconds,
                    head_seconds=head_seconds,head_time_includes='gather/H2D/head/D2H; excludes encoder/retrieval',
                    hardware_sharing='shared; not isolated single-method latency'))
                key=feature_key(ds,image);path=out/'grids'/(key+'.npz')
                # Reference IDs retain canonical angle/token provenance per source.
                arrays.update(matched_reference_ids=match.ids,matched_distances=match.distances,
                              kept_cells=match.cells)
                np.savez_compressed(path,**arrays)
                entry=dict(dataset=ds,class_name=sc['class_name'],image=image,role=role,
                           path=str(path.relative_to(out)),sha256=runtime.sha(path),
                           source_ids=[s.source_id for s in sources])
                if role=='test':
                    bm=oldmaps[ds,image];bp=old/bm['path']
                    if runtime.sha(bp)!=bm['sha256']:raise RuntimeError('Original baseline map changed')
                    entry.update(baseline_path=str(bp),baseline_sha256=bm['sha256'])
                grids.append(entry)
                rows.append(dict(dataset=ds,class_name=sc['class_name'],image=image,role=role,scores=scores))
            if role=='calibration':
                r=[r for r in rows if r['dataset']==ds and r['class_name']==sc['class_name']]
                taus[ck]={a:float(np.quantile([x['scores'][a] for x in r],.95,method='linear')) for a in ALL_ARMS}
        if role=='calibration':
            runtime.write_new(out/'thresholds.json',taus);tau_hash=runtime.sha(out/'thresholds.json')
        elif runtime.sha(out/'thresholds.json')!=tau_hash:raise RuntimeError('Thresholds changed during test')
    cache.verify_all();runtime.permission('target_scoring')
    runtime.write_new(out/'scope.json',scope)
    runtime.write_new(out/'scores.json',rows);runtime.write_new(out/'grids.json',grids)
    runtime.write_new(out/'checkpoint_receipt.json',dict(training_seal_sha256=runtime.sha(seal_path),
               checkpoints=checkpoints,mid_manifest_sha256=runtime.sha(mid_manifest),new_updates=0,
               prediction_timings=timings,standalone_official_inference_latency='NOT_MEASURED_CACHED_BASELINE'))
    files={name:runtime.sha(out/name) for name in ('scope.json','scores.json','grids.json','thresholds.json','checkpoint_receipt.json')}
    files.update({r['path']:r['sha256'] for r in grids})
    runtime.write_new(out/'score_seal.json',dict(status='SEALED_BEFORE_NEW_GT',files=files,
                 source_contract_sha256=runtime.sha(runtime.CONTRACT),arms=list(ALL_ARMS),GT_decodes=0))
    validate_prediction_seal(out)
    return out


def validate_prediction_seal(run):
    run=Path(run);seal=runtime.read(run/'score_seal.json')
    if seal.get('status')!='SEALED_BEFORE_NEW_GT' or seal.get('arms')!=list(ALL_ARMS):
        raise ValueError('Unsealed or wrong-arm predictions')
    required={'scope.json','scores.json','grids.json','thresholds.json','checkpoint_receipt.json'}
    if (not required.issubset(seal.get('files',{})) or seal.get('GT_decodes')!=0
            or seal.get('source_contract_sha256')!=runtime.sha(runtime.CONTRACT)):
        raise ValueError('Missing producer seal bindings or wrong execution contract')
    for rel,digest in seal['files'].items():
        path=(run/rel).resolve()
        if not path.is_relative_to(run.resolve()) or runtime.sha(path)!=digest:
            raise RuntimeError('Sealed file changed or escaped run')
    scope=runtime.read(run/'scope.json')
    original=runtime.read(runtime.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json')['scope']
    if scope!=original:raise ValueError('Target stageA cohort changed')
    rows=runtime.read(run/'scores.json');gs=runtime.read(run/'grids.json');taus=runtime.read(run/'thresholds.json')
    paths=[r['path'] for r in gs]
    if len(set(paths))!=459 or set(seal['files'])!=required|set(paths):
        raise ValueError('Seal must bind exactly fiveJSON and459 unique grids')
    if set(taus)!={s['dataset']+'/'+s['class_name'] for s in scope}:
        raise ValueError('Threshold class coverage mismatch')
    checkpoint=runtime.read(run/'checkpoint_receipt.json');active=runtime.read(runtime.CONTRACT)
    if (checkpoint.get('training_seal_sha256')!=active.get('training_seal_sha256')
            or checkpoint.get('mid_manifest_sha256')!=active.get('mid_manifest_sha256')
            or checkpoint.get('new_updates')!=0 or len(checkpoint.get('checkpoints',[]))!=8
            or {r['arm'] for r in checkpoint['checkpoints']}!=set(ARMS)):
        raise ValueError('Unbound last-checkpoint/mid identity')
    for row in checkpoint['checkpoints']:
        if runtime.sha(row['file'])!=row['sha256']:raise RuntimeError('Loaded checkpoint bytes changed')
    expected={(s['dataset'],im):role for s in scope for role in ('calibration','test') for im in s[role]}
    classes={(s['dataset'],im):s['class_name'] for s in scope for role in ('calibration','test') for im in s[role]}
    lookup={(r['dataset'],r['image']):r for r in rows};gridindex={(r['dataset'],r['image']):r for r in gs}
    if len(rows)!=459 or len(gs)!=459 or lookup.keys()!=expected.keys() or gridindex.keys()!=expected.keys():
        raise ValueError('Duplicate/missing/extra predictions')
    for key,role in expected.items():
        r=lookup[key];e=gridindex[key]
        if (r['role']!=role or e['role']!=role or set(r['scores'])!=set(ALL_ARMS)
                or r['class_name']!=classes[key] or e['class_name']!=classes[key]):
            raise ValueError('Prediction role/arm mismatch')
        if not np.isfinite(list(r['scores'].values())).all():raise ValueError('Nonfinite scores')
        if seal['files'].get(e['path'])!=e['sha256']:raise ValueError('Unbound prediction arrays')
    for sc in scope:
        ck=sc['dataset']+'/'+sc['class_name']
        if set(taus[ck])!=set(ALL_ARMS):raise ValueError('Threshold arms mismatch')
        for arm in ALL_ARMS:
            values=[lookup[sc['dataset'],im]['scores'][arm] for im in sc['calibration']]
            if len(values)!=20 or float(np.quantile(values,.95,method='linear'))!=taus[ck][arm]:
                raise ValueError('Frozen normal20 q95 mismatch')
    return scope,rows,gridindex,taus


def encode_target_mid(original,data_roots,destination,budget,device='cpu'):
    """Exact587 same-input forwards; no GT decoding or target-derived fitting."""
    runtime.permission('encoder')
    if budget is None:raise PermissionError('Shared workflow budget required')
    from PIL import Image
    from .features import OfficialEncoder
    inventory=runtime.read(runtime.ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json')
    scope=runtime.read(runtime.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json')['scope']
    assets={(s['dataset'],im):a for s in scope for im,a in s['expected_assets'].items()}
    if len(inventory['entries'])!=587:raise ValueError('Expected exact587 target views')
    out=runtime.fresh_output(destination);encoder=OfficialEncoder(original,device);rows=[]
    for e in inventory['entries']:
        budget.check();path=Path(data_roots[e['dataset']])/e['image']
        if runtime.sha(path)!=assets[e['dataset'],e['image']]['image_sha256']:
            raise RuntimeError('Target source image identity changed')
        rgb=np.asarray(Image.open(path).convert('RGB'))
        if e['angle']:rgb=encoder.rotate(rgb,e['angle'])
        tensor,grid=encoder.wrapper.prepare_image(rgb)
        inp=hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
        if list(grid)!=e['grid'] or inp!=e['input_sha256']:raise RuntimeError('Target encoder input mismatch')
        if runtime.sha(e['path'])!=e['sha256']:raise RuntimeError('Pinned whole features changed')
        budget.before_view();middle,deep=encoder.encode(tensor,mid=True);budget.check()
        with np.load(e['path'],allow_pickle=False) as old:
            error=float(np.abs(deep-old['features']).max())
        if error>2e-5:raise RuntimeError('Layer11 differs from pinned final-DINO')
        file=e['key']+'.npz'
        np.savez_compressed(out/file,mid=middle,deep=deep,grid=grid,input_sha256=inp)
        rows.append(dict(key=e['key'],file=file,sha256=runtime.sha(out/file),deep_error=error))
    expected=runtime.read(runtime.ROOT/'research/outputs/reference_difference_design_v1/architecture_protocol.json')
    manifest=out/'mid_manifest.json'
    runtime.write_new(manifest,dict(status='QUALIFIED_TARGET_MID_CACHE',layers=[5,11],norm=True,
             weight_sha256=expected['provenance']['weight_expected_sha256'],records=rows,new_views=587))
    return manifest


def run_stage_a(contract_path):
    """Single bounded extraction→last-checkpoint→cal/seal→GT workflow, no retry."""
    import time
    import traceback
    from .features import encode_auxiliary,FeatureRepository
    from .features import require_manifest
    from .training import train_heads
    with execution_contract(contract_path,'workflow') as c:
        # Budget and stage flags are explicit, never inherited from a toy PASS.
        if c.get('stageB_or_full') is not False:raise PermissionError('Only frozen stageA allowed')
        # Source identity and qualification before even an approved GPU context.
        if runtime.sha(c['auxiliary_manifest'])!=c.get('auxiliary_manifest_sha256'):
            raise RuntimeError('Auxiliary source manifest not frozen in execution contract')
        require_manifest(runtime.read(c['auxiliary_manifest']))
        if c.get('qualified_mid_manifest') is not None:
            if runtime.sha(c['qualified_mid_manifest'])!=c.get('qualified_mid_manifest_sha256'):
                raise RuntimeError('Reused mid manifest not frozen before workflow')
        limiter,resources=configure_execution(c['device'])
        out=runtime.fresh_output(c['output'])
        runtime.write_new(out/'resource_snapshot.json',resources)
        budget=runtime.WorkflowBudget(out,'workflow');started=time.monotonic();stage_times={}
        try:
            t=time.monotonic()
            feature_manifest=encode_auxiliary(c['auxiliary_manifest'],c['original_source'],c['data_roots'],
                         out/'auxiliary_features',device=c['device'],budget=budget)
            stage_times['auxiliary_encoding_preprocessing_IO']=time.monotonic()-t;t=time.monotonic()
            provider=FeatureRepository(c['auxiliary_manifest'],feature_manifest)
            train_heads(provider,out/'training',device=c['device'],budget=budget)
            stage_times['all_heads_training_and_proxy_validation']=time.monotonic()-t;t=time.monotonic()
            # Reused mid must pass all587 identities; otherwise encode exactly587.
            mid=c.get('qualified_mid_manifest')
            if mid is None:mid=encode_target_mid(c['original_source'],c['data_roots'],out/'target_mid',budget,c['device'])
            else:TargetCache(mid).verify_all()
            stage_times['target_mid_encode_or_cache_qualification']=time.monotonic()-t;t=time.monotonic()
            # Bind generated artifacts in a new execution receipt, preserving the
            # user-reviewed input contract and original CPU contract bytes.
            active={**c,'training_seal_sha256':runtime.sha(out/'training/training_seal.json'),
                    'mid_manifest_sha256':runtime.sha(mid)}
            active_path=out/'active_contract.json';runtime.write_new(active_path,active)
            previous=runtime.CONTRACT
            try:
                runtime.CONTRACT=active_path
                prediction=predict_stage_a(out/'training',mid,out/'predictions',budget,c['device'])
                stage_times['twelve_arm_prediction_and_sealing']=time.monotonic()-t;t=time.monotonic()
                from .sealed_evaluation import evaluate_sealed
                from scripts.context_mixture.evaluate import load_gt
                _,_,prediction_entries,_=validate_prediction_seal(prediction)
                def pixel_map(row,arm):
                    e=prediction_entries[row['dataset'],row['image']]
                    if runtime.sha(e['baseline_path'])!=e['baseline_sha256']:
                        raise RuntimeError('Original baseline map changed')
                    with np.load(e['baseline_path'],allow_pickle=False) as z:return z[arm].copy()
                result=evaluate_sealed(prediction,load_gt,pixel_map,budget)
                stage_times['sealed_GT_evaluation']=time.monotonic()-t
                runtime.write_new(out/'evaluation.json',result)
            finally:runtime.CONTRACT=previous
            budget.check()
            runtime.write_new(out/'workflow_receipt.json',dict(status='COMPLETE',
                    elapsed_seconds=time.monotonic()-started,encoder_views=budget.views,
                    optimizer_updates=budget.updates,stageB_or_full=False,
                    stage_wall_seconds=stage_times,
                    peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
                    peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0,
                    source_contract_sha256=runtime.sha(contract_path)))
        except BaseException:
            runtime.write_new(out/'failure.json',dict(status='STOPPED',error=traceback.format_exc(),
                    elapsed_seconds=time.monotonic()-started,encoder_views=budget.views,
                    optimizer_updates=budget.updates,automatic_retry=False))
            raise
        return out


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract',required=True,type=Path)
    args=p.parse_args();run_stage_a(args.contract)


if __name__=='__main__':main()
