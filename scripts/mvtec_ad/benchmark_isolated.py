"""Bounded MVTec isolated efficiency; default is CPU-only preflight.

Adapted from scripts/closeout/benchmark_isolated.py, SHA256 41f594120ade0336cd52ba623225ed71da94b5ba0281340549137e4adc6b548d.
Uses the frozen MVTec model helpers and per-class query-mask policy. Runtime
score AND map parity are mandatory; preparation is not completed measurement.
"""
from pathlib import Path
import argparse,os,sys,time,subprocess,csv,json,hashlib,fcntl


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def budget_guard():
    if time.monotonic()>DEADLINE:raise RuntimeError('BENCHMARK_WALL_LIMIT')
def count_forward():
    global FORWARDS
    budget_guard();FORWARDS+=1
    if FORWARDS>5250:raise RuntimeError('BENCHMARK_FORWARD_LIMIT')
def require_idle():
    if resource_snapshot()['other_compute_process_count']:raise RuntimeError('OTHER_GPU_PROCESS_STOP_SELF_ONLY')

def gpu(fn):
    budget_guard()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter();value=fn();torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()
    if peak>6*1024**3:raise RuntimeError("GPU_MEMORY_LIMIT")
    return value,time.perf_counter()-t,peak


def resource_snapshot():
    proc=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    others=[]
    for row in csv.reader(proc.stdout.splitlines()):
        if len(row)<2:continue
        pid=int(row[0].strip())
        if pid==os.getpid():continue
        mem=row[1].strip();others.append({'pid':pid,'used_memory_mib':int(mem) if mem.isdigit() else None})
    gpu_info=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout.strip()
    return dict(other_compute_process_count=len(others),other_compute_processes=others,device_status_csv=gpu_info,observed_unix=time.time())


def summarize(rows):
    return dict(mean_e2e_ms=float(np.mean([r['e2e_seconds'] for r in rows])*1000),median_e2e_ms=float(np.median([r['e2e_seconds'] for r in rows])*1000),p95_e2e_ms=float(np.quantile([r['e2e_seconds'] for r in rows],.95))*1000,gpu_peak_allocated_bytes=max(r['gpu_peak_bytes'] for r in rows),image_samples=len(rows))




def progress(stage,**kw):
    print(stage,kw,flush=True)

def main(method,track):
    global FORWARDS
    p,m=protocol();torch.set_num_threads(4);cv2.setNumThreads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.deterministic=(method=='ae')
    start=time.perf_counter();model=None;text=None
    if method=='ad':model=load_dino();from src.utils import rotate_image,dists2map
    elif method=='ac':
        model,prompt=load_ac()
        with torch.inference_mode():
            pp,ids,compound=prompt(cls_id=None);text=model.encode_text_learn(pp,ids,compound).float();text=F.normalize(torch.stack(torch.chunk(text,2,0),dim=1),dim=-1)
        from AnomalyCLIP_lib import compute_similarity,get_similarity_map
    model_load_seconds=time.perf_counter()-start;results=[]
    for cls,spec in m['classes'].items():
        ids=PLAN['samples'][cls]
        for k in p['shots'] if method=='ad' else [4 if method.startswith('template') else 0]:
            cid=config_id(method,track,k,17) if method=='ad' else config_id(method,track)
            bank=None;refs=spec['references']['17'][str(k)] if k else []
            budget_guard();require_idle()
            t=time.perf_counter();reference_encoder_seconds=0
            def dino_image(path,angle=0):
                count_forward()
                source=np.asarray(Image.open(verified_image_path(path)).convert('RGB')).copy() if track=='native_ad448' else rgb(path)
                if angle:source=rotate_image(source,angle)
                if track=='native_ad448':tensor,grid=model.prepare_image(source)
                else:tensor=TF.normalize(TF.to_tensor(source),(.485,.456,.406),(.229,.224,.225));grid=(32,32)
                f,seconds,peak=gpu(lambda:model.extract_features(tensor))
                return f,grid,source.shape,seconds,peak
            if method=='ad':
                features=[]
                for ref in refs:
                    for angle in p['ad']['angles']:
                        f,_,_,seconds,_=dino_image(ref,angle);features.append(f);reference_encoder_seconds+=seconds
                bank=F.normalize(torch.from_numpy(np.concatenate(features)).cuda(),dim=1);bank_bytes=bank.numel()*bank.element_size();bank_items=len(bank)
            elif method.startswith('template'):
                templates=[rgb(ref).astype(np.float32)/255 for ref in refs];descriptors=np.stack([cv2.resize(x,(56,56)) for x in templates]);bank_bytes=sum(x.nbytes for x in templates);bank_items=len(templates)
            elif method=='ae':
                model=ConvAE().cuda();state=torch.load(RUN/'ae'/cls/'best.pth',map_location='cpu',weights_only=True);model.load_state_dict(state['model']);model.eval().requires_grad_(False);bank_bytes=bank_items=0
            else:bank_bytes=bank_items=0
            bank_build_seconds=time.perf_counter()-t
            class_model_load_seconds=bank_build_seconds if method=='ae' else 0
            if method=='ae':bank_build_seconds=0
            point_threshold=read(ROOT/'research/outputs/course_p1p2_mvtec_ad_v1/metrics_by_class.json')[cid][cls]['map_threshold']
            def predict(image):
                budget_guard()
                torch.cuda.synchronize();t=time.perf_counter()
                registration_seconds=0
                if method=='ad':
                    f,grid,source_shape,extract_seconds,ep=dino_image(image);score_start=time.perf_counter();np.random.seed(p['ad']['pca_seed']);keep=model.compute_background_mask(f,grid,threshold=p['ad']['mask_pca_threshold'],masking_type=p['ad']['masking_by_class'][cls]).reshape(grid);q=F.normalize(torch.from_numpy(f).cuda(),dim=1)
                    d,score_s,sp=gpu(lambda:torch.cat([(1-(chunk@bank.T).max(1).values).clamp_min(0) for chunk in q.split(512)]).cpu().numpy())
                    d=np.where(keep,d.reshape(grid),0).astype(np.float64);score=top_score(d);amap=dists2map(d,source_shape if track=='native_ad448' else (448,448,3))
                    if track=='native_ad448':amap=cv2.resize(amap,(448,448))
                    peak=max(ep,sp)
                elif method=='ac':
                    count_forward()
                    size=448 if track=='common448' else 518;source=rgb(image,size,native=size==518);x=TF.normalize(TF.to_tensor(source),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))[None]
                    (g,patches),extract_seconds,ep=gpu(lambda:model.encode_image(x.cuda(),[24],DPAM_layer=20))
                    score_start=time.perf_counter()
                    def scoring():
                        score=((F.normalize(g,dim=-1)@text.permute(0,2,1))/.07).softmax(-1)[0,0,1];maps=[]
                        for patch in patches:
                            sim,_=compute_similarity(F.normalize(patch,dim=-1),text[0]);sm=get_similarity_map(sim[:,1:,:],size);maps.append((sm[...,1]+1-sm[...,0])/2)
                        return float(score),torch.stack(maps).sum(0)[0].cpu().numpy()
                    (score,amap),score_s,sp=gpu(scoring);amap=gaussian_filter(amap,4)
                    if size!=448:amap=cv2.resize(amap,(448,448))
                    peak=max(ep,sp)
                elif method=='ae':
                    count_forward()
                    x=TF.to_tensor(rgb(image))[None];amap,extract_seconds,peak=gpu(lambda:(model(x.cuda())-x.cuda()).square().mean(1)[0].cpu().numpy());score_start=time.perf_counter();amap=gaussian_filter(amap,4);score=top_score(amap);score_s=0
                else:
                    q=rgb(image).astype(np.float32)/255;idx=int(np.argmin(((descriptors-cv2.resize(q,(56,56)))**2).mean((1,2,3))));registration_start=time.perf_counter();r=align_template(templates[idx],q)[0] if method=='template' else templates[idx];registration_seconds=time.perf_counter()-registration_start if method=='template' else 0;score_start=time.perf_counter();amap=gaussian_filter(np.abs(q-r).mean(2),4);score=top_score(amap);extract_seconds=None;score_s=None;peak=0
                amap=np.asarray(amap,dtype=np.float32)
                predicted_mask=operating_mask(amap,point_threshold,cid)
                torch.cuda.synchronize()
                scoring_and_map_seconds=time.perf_counter()-score_start
                e2e_seconds=time.perf_counter()-t
                expected_path=RUN/'predictions'/cid/cls/f'{__import__("hashlib").sha256(image.encode()).hexdigest()[:20]}.json'
                meta=read(expected_path)
                rel=expected_path.relative_to(RUN).as_posix()
                if sha(expected_path)!=FREEZE['metadata_sha256'][rel]:raise RuntimeError('FORMAL_META_CHANGED')
                if sha(expected_path.with_suffix('.npz'))!=meta['map_sha256']:raise RuntimeError('FORMAL_MAP_CHANGED')
                expected=meta['score']
                with np.load(expected_path.with_suffix('.npz'),allow_pickle=False) as z:formal_map=z['map']
                map_error=float(np.abs(amap.astype(float)-formal_map).max())
                if map_error>2e-5:raise RuntimeError('BENCHMARK_MAP_MISMATCH')
                mask_disagreements=int(np.count_nonzero(predicted_mask!=operating_mask(formal_map,point_threshold,cid)))
                error=abs(float(score)-expected)
                if error>2e-5:raise RuntimeError(f'Benchmark score mismatch {cid} {image}: {error}')
                return dict(image=image,formal_map_max_abs_error=map_error,mask_disagreements=mask_disagreements,formal_score_abs_error=error,e2e_seconds=e2e_seconds,feature_or_reconstruction_seconds=extract_seconds,scoring_kernel_seconds=score_s,scoring_and_map_seconds=scoring_and_map_seconds,registration_seconds=registration_seconds,gpu_peak_bytes=peak,score=score)
            # Warm filesystem pages equally, without caching decoded images/features.
            for image in ids:rgb(image)
            require_idle();resource_before=resource_snapshot()
            with torch.inference_mode():
                predict(ids[0]);predict(ids[1]);rows=[predict(image) for image in ids]
            require_idle()
            r=dict(configuration=cid,class_name=cls,resource_before=resource_before,resource_after=resource_snapshot(),summary=summarize(rows),samples=rows,reference_ids=refs,bank_build_seconds=bank_build_seconds,reference_encoder_seconds=reference_encoder_seconds,class_model_load_seconds=class_model_load_seconds,bank_bytes=bank_bytes,bank_items=bank_items,model_load_seconds=model_load_seconds)
            results.append(r);save(BENCH/f'benchmark_{method}_{track}.json',dict(status='RUNNING',results=results));progress('benchmark',configuration=cid,class_name=cls,mean_e2e_ms=r['summary']['mean_e2e_ms'])
            del bank
            if method=='ae':del model;model=None
            torch.cuda.empty_cache()
    save(BENCH/f'benchmark_{method}_{track}.json',dict(status='COMPLETE',runner_sha256=sha(Path(__file__)),model_module_sha256=sha(ROOT/'research/course/mvtec_ad_baselines/models.py'),source_pins_sha256=sha(ROOT/'research/course/source_snapshots.json'),protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,dtype='float32',tf32=False,warmup_images=2,images_per_class_config=8,torch_cpu_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads(),filesystem='pre-read measured files; fresh decode/preprocess on every timed query',sample_selection='evenly spaced official test IDs, no label selection',timing='filesystem image decode and preprocessing through score/map; excludes model load and separately listed bank build; synchronized batch1',memory='torch max_memory_allocated, isolated configured bank; excludes CUDA context and other processes',results=results))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--run',action='store_true',help='Explicitly execute frozen benchmark after idle/source gates; otherwise preflight only')
    args=ap.parse_args();ROOT=args.root.resolve();BENCH=args.out.resolve()
    assert not BENCH.is_relative_to(ROOT/'runs') and not BENCH.is_relative_to(ROOT/'data')
    BENCH.mkdir(parents=True,exist_ok=False)
    p=read(ROOT/'research/course/mvtec_ad_baselines/protocol.json');m=read(ROOT/'research/course/mvtec_ad_v1/manifest.json')
    ident=read(ROOT/'runs/course_p1p2_mvtec_ad_v1/run_identity.json')
    for rel,h in ident['input_code_weight_sha256'].items():
        if not rel.startswith('official_source_tree/'):assert sha(ROOT/rel)==h,rel
    pins=read(ROOT/'research/course/source_snapshots.json')
    for name,d in pins.items():
        for rel,h in d['files'].items():assert sha(ROOT/'third_party'/name/rel)==h
    assert len(m['classes'])==15 and p['shots']==[1,2,4,8]
    samples={c:[spec['test'][i*(len(spec['test'])-1)//7] for i in range(8)] for c,spec in sorted(m['classes'].items())}
    assert all(len(set(v))==8 for v in samples.values())
    PLAN=dict(schema='mvtec-isolated-efficiency-plan-v1',classes=15,class_configurations=195,
        measured_queries=1560,warmup_queries=390,model_forward_limit=5250,
        query_model_forwards=1650,reference_model_forwards=3600,seed=17,
        max_wall_seconds=2700,max_gpu_allocated_bytes=6*1024**3,
        samples=samples,selection='Eight evenly spaced official test IDs per class; no labels or scores used. First two warm up each class/config.',
        stages=[['template','common448'],['template_noalign','common448'],['ae','common448'],
                ['ad','common448'],['ad','native_ad448'],['ac','common448'],['ac','native_ac518']],
        score_and_map_tolerance=2e-5,source_sha256=sha(__file__),
        protocol_sha256=sha(ROOT/'research/course/mvtec_ad_baselines/protocol.json'),
        manifest_sha256=sha(ROOT/'research/course/mvtec_ad_v1/manifest.json'),
        model_module_sha256=sha(ROOT/'research/course/mvtec_ad_baselines/models.py'),
        limitations='Forward budget counts image-encoder/reconstructor calls, excluding text-prompt encoding in model-load time. Preflight is not GPU operator qualification. Every timed/warmup query must match frozen score and map; binary-mask differences are separately recorded.')
    save(BENCH/'plan.json',PLAN);snap=resource_snapshot()
    status='BLOCKED_OTHER_COMPUTE_PROCESS' if snap['other_compute_process_count'] else 'READY_NOT_RUN'
    assert 'torch' not in sys.modules, 'PREFLIGHT_MUST_NOT_IMPORT_MODELS'
    save(BENCH/'preflight.json',dict(status=status,resources=snap,model_imported=False,new_model_forwards=0,plan_sha256=sha(BENCH/'plan.json')))
    if not args.run or status!='READY_NOT_RUN':
        print(json.dumps(dict(status=status,new_model_forwards=0)));sys.exit(0 if not args.run else 2)
    lock=open('/tmp/aiaa3201-'+p['resources']['gpu_uuid']+'.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);require_idle()
    os.environ['CUDA_VISIBLE_DEVICES']=p['resources']['gpu_uuid'];os.environ['XFORMERS_DISABLED']='1'
    sys.path.insert(0,str(ROOT))
    import cv2,numpy as np,torch
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    from research.course.mvtec_ad_baselines.common import DATA,RUN,PROTOCOL,MANIFEST,read,save,sha,protocol,config_id,verified_image_path
    from research.course.mvtec_ad_baselines.models import rgb,top_score,load_dino,load_ac,ConvAE,align_template
    from research.course.operating import operating_mask
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(min(.15,6*1024**3/torch.cuda.get_device_properties(0).total_memory),0)
    DEADLINE=time.monotonic()+2700;FORWARDS=0;FREEZE=read(RUN/'score_freeze.json')
    try:
        for method,track in PLAN['stages']:
            require_idle();main(method,track);torch.cuda.empty_cache()
        assert FORWARDS==5250, 'Incomplete image-forward budget'
        save(BENCH/'execution.json',dict(status='COMPLETE',model_forwards=FORWARDS,plan_sha256=sha(BENCH/'plan.json')))
    except BaseException as exc:
        save(BENCH/'execution.json',dict(status='STOPPED_ON_ERROR',model_forwards=FORWARDS,error=repr(exc),automatic_retry=False))
        raise
