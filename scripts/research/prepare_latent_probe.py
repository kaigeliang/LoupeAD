"""Freeze native-coordinate latent diagnostics and check surviving normal caches.

plan reads metadata only; preflight authenticates RGB/views and twelve surviving
normal H arrays and tests CPU sampling/matching. Neither command loads an encoder.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,gzip,hashlib,importlib.util,json,time,sys
from pathlib import Path
import numpy as np
import latent_probe_core as core

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def gzwrite(p,v):
    with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:f.write(json.dumps(v,separators=(',',':')).encode())

def plan(repo,metadata,out):
    assert not out.exists();t=read(metadata/'test_bundle.json');n=read(metadata/'normal_bundle.json');nv={r['image_id']:r for r in read(metadata/'normal_views.json')}
    assert sha(metadata/'test_bundle.json')=='84a945856408b2902c44410d82d0b6e7d7cd804f93bb4993bc1e7d7512d4a5b9'
    assert sha(metadata/'normal_bundle.json')=='dede3ad78cd440ca2c28541bf039c842e173b3c9dc4b81212256c2946383a329'
    fp=repo/'research/outputs/cvpr_feasibility_v1/feature_control_protocol.json';f=read(fp);groups=f['groups'];normal={r['image_id']:r for r in n['images']}
    test={(r['class_name'],r['condition'],r['image_id']):r for r in t['images']};assert len(test)==3840
    path=repo/'research/outputs/multiscale_region_v1/prediction/predictions.jsonl.gz'
    with gzip.open(path,'rt') as stream:preds=[json.loads(x) for x in stream]
    queries=[];needed=collections.defaultdict(set)
    for r in preds:
        e=test[r['class_name'],r['condition'],r['image']];x0,y0,x1,y1=r['boxes'][0];assert x1-x0==y1-y0==1
        loc=core.locate([x0,y0],e['native_wh'],e['boxes_native_half_open']);needed[r['image'],r['condition']].add(loc['tile'])
        queries.append(dict(class_name=r['class_name'],seed=r['seed'],condition=r['condition'],image=r['image'],peak_xy=[x0,y0],**loc))
    tests=[]
    for (image,condition),tiles in sorted(needed.items()):
        e=next(e for e in test.values() if e['image_id']==image and e['condition']==condition)
        tests.append(dict(image=image,class_name=e['class_name'],condition=condition,tiles=sorted(tiles),native_wh=e['native_wh'],boxes_native=e['boxes_native_half_open'],RGB_sha256=e['source_image_file_sha256'],view_sha256={str(i):e['view_payload_sha256'][i] for i in tiles}))
    references=[];parity=[]
    refs=sorted({i for g in groups.values() for ids in g['references'].values() for i in ids});assert len(refs)==71
    for image in refs:
        e=normal[image];assert e['role']=='reference'
        references.append(dict(image=image,class_name=e['class_name'],native_wh=e['native_wh'],RGB_sha256=e['source_image_file_sha256'],view_sha256=nv[image]['view_payload_sha256'],old_H=e['H']))
    for cls,g in groups.items():
        for j,image in enumerate(sorted(g['normal_fit'])[:2]):
            e=normal[image];parity.append(dict(image=image,class_name=cls,native_wh=e['native_wh'],RGB_sha256=e['source_image_file_sha256'],view_sha256=nv[image]['view_payload_sha256'],old_H=e['H'],encode_tiles=[0] if j==0 else [0,1,2]))
    budget=dict(test_images=960,test_conditions=3840,query_rows=11520,unique_test_views=sum(len(r['tiles']) for r in tests),reference_images=71,reference_views=71*32,parity_views=sum(len(r['encode_tiles']) for r in parity),
                query_vector_bytes=11520*384*4,reference_npy_bytes=71*(8*4*32*32*384*4+128),temporary_full_test_feature_cache_bytes=0)
    budget['total_encoder_views']=sum(budget[k] for k in ('unique_test_views','reference_views','parity_views'))
    request=dict(test=tests,queries=queries,references=references,parity=parity,reference_ids={c:g['references'] for c,g in groups.items()},budget=budget)
    out.mkdir(parents=True);gzwrite(out/'request.json.gz',request)
    protocol=dict(version='DIRECTION_VS_SCALAR_LATENT_DIAGNOSTIC_V1',state='PREPARED_CPU_ONLY_GPU_NOT_AUTHORIZED',request_sha256=sha(out/'request.json.gz'),
        input_sha256={str(fp.relative_to(repo)):sha(fp),str(path.relative_to(repo)):sha(path)},
        source_sha256={p.name:sha(p) for p in [Path(__file__),Path(core.__file__),repo/'scripts/research/export_crop_features.py']},
        old_bundle_sha256={'test':sha(metadata/'test_bundle.json'),'normal':sha(metadata/'normal_bundle.json'),'normal_views':sha(metadata/'normal_views.json')},
        geometry_sha256='424aaf1250198e1cdac8374798fbc46240cba6ff2a64dc1b7a7722407c1a498f',weight_sha256=n['weight_sha256'],
        source_inventory_sha256='237f3fd6010eb1ea8973cd7d0a2c3a4c5da5386964feb828e272b8bc4651a4c7',
        question='Does full local feature direction retain transferable defect information beyond the norm of exactly the same residual?',
        peak='Frozen HF global maximum for EVERY image, including no-positive-blob images. No GT or old-error selection.',
        coordinates='Canvas pixel center mapped through exact native dimensions and native half-open crop boxes; choose containing tile with largest normalized edge margin, ties TL/TR/BL/BR. Bilinear sample32grid with edge clamp, then L2 normalize. This is a new sampled descriptor, NOT exact HF score reconstruction.',
        reference='Same original K4 IDs per seed, all8rotations*4crops*1024tokens=131072. No coreset, normal-fit expansion, or GT-selected reference. FP64 chunked exact Euclidean search; first bank-order tie.',
        arms={'RAW_HF':'Existing score, diagnostic baseline','SCALAR':'HF score and selected residual L2 norm','DIRECTION':'SCALAR plus unit signed residual384 (zero if norm<=1e-12)',
              'ABS_DIRECTION':'SCALAR plus absolute unit residual384; sign control','INSTANCE':'SCALAR plus q384 and nearest-normal n384',
              'RANDOM_SIGN':'DIRECTION multiplied by original-ID-seeded independent random +/-1 channel signs; preserves residual length/dimension, destroys common coordinate sign across originals without cross-image feature mixing'},
        probe='Fixed training-only StandardScaler plus L2 LogisticRegression C=1,lbfgs,max_iter=3000,tol1e-6; same old GROUP5 and LOCO partitions, per class/label-balanced original weights. Real development labels used, NOT normal-only or strict upper bound.',
        primary='LOCO DIRECTION-SCALAR: small AUROC gain>=0.01 with paired original bootstrap95% lower>0, standardized pAUROC05 gain>=0.01, no class small-AUC drop<-0.02. Also report comparisons to RAW_HF and RANDOM_SIGN, all oracle FP/FN and small-hit changes; no baseline promotion from AUC alone.',
        secondary='INSTANCE versus DIRECTION assesses whether instance information remains useful beyond residual direction; ABS_DIRECTION checks signed information. No classifier/threshold/seed sweep.',
        evaluation='Reuse fixed old development row IDs, labels, small components, GROUP5/LOCO partitions and1000 conditional paired-bootstrap definition. Test-normal oracle threshold remains diagnostic only. No deployable new threshold.',
        selected_export='Re-encode only needed test tiles, immediately save sampled vectors and discard full query grids; preserve all71 reference H arrays for reproducible CPU matching. Verify pixel view hashes before encoding; new lineage, never restore old-byte identity by assumption.',
        parity='12 surviving normal H arrays: six batch1 and six batch3 selected crops,24views; per-token maxabs<=2e-5, rtol0, reject before reference/test encoding if failed.',
        resources={'GPU_authorized':False,'GPU_max_allocated_bytes':6442450944,'GPU_wall_limit_seconds':1800,'CPU_threads':2,'CPU_match_RSS_limit_bytes':2147483648,'CPU_match_wall_limit_seconds':900,'minimum_free_disk_bytes':10737418240},budget=budget,
        stop='Missing input/identity/parity or resource limit stops. No automatic GPU, restart, hypothesis change or broader export. Not a novel residual-learning claim.')
    save(out/'protocol.json',protocol);print(json.dumps(budget,indent=2))

def preflight(root,normal_root,stage,out):
    assert not out.exists();started=time.monotonic();p=read(stage/'protocol.json');req=read(stage/'request.json.gz');assert sha(stage/'request.json.gz')==p['request_sha256']
    assert sha(root/'geometry.py')==p['geometry_sha256'] and sha(root/'assets/weights/dinov2_vits14_pretrain.pth')==p['weight_sha256']
    assert sha(root/'source_inventory.json')==p['source_inventory_sha256']
    vendor=read(root/'source_inventory.json')['dinov2_source_sha256']
    for name,h in vendor.items():assert sha(root/'assets/third_party/dinov2'/name)==h,name
    assert sha(normal_root/'bundle.json')==p['old_bundle_sha256']['normal']
    for n in ('prepare_latent_probe.py','latent_probe_core.py','export_crop_features.py'):assert sha(Path(__file__).parent/n)==p['source_sha256'][n]
    import cv2,PIL
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False);geometry=module('latent_frozen_geometry',root/'geometry.py');helper=module('latent_frozen_helper',Path(__file__).parent/'export_crop_features.py')
    verified={};count=0;normal_arrays={};missing_ref=[]
    def check_image(r):
        image=r['image']
        if image not in verified:
            h=sha(root/'assets/rgb'/image);assert h==r['RGB_sha256'];verified[image]=h
    # Reference view validation reads images only; no old reference feature payload is needed here.
    for r in req['references']:
        check_image(r);_,views,record=helper.branch_views(geometry,root,r['image'],True)
        assert helper.view_hashes(views['H'])==r['view_sha256'];count+=32
        if not (normal_root/r['old_H']['path']).exists():missing_ref.append(r['image'])
    print(json.dumps(dict(stage='reference_RGB_views_checked',views=count,elapsed=time.monotonic()-started)),flush=True)
    for r in req['parity']:
        check_image(r);_,views,_,wh=geometry.load_views(root,r['image'],'clean');assert helper.view_hashes(views)==r['view_sha256'];count+=4
        file=normal_root/r['old_H']['path'];assert sha(file)==r['old_H']['sha256'];a=np.load(file,allow_pickle=False);helper.validate_features(a,(4,32,32,384));normal_arrays[r['image']]=a
    sample_checks=0;max_error=0.;match_seconds=0
    for cls in sorted({r['class_name'] for r in req['parity']}):
        aa=[r for r in req['parity'] if r['class_name']==cls];r=aa[0];other=aa[1];points=[(0,0),(447,447),(223,223),(192,192),(255,255)]
        qs=[]
        for point in points:
            loc=core.locate(point,r['native_wh'],geometry.boxes(*r['native_wh']));q=core.sample(normal_arrays[r['image']][loc['tile']],loc['token_xy']);qs.append(q)
        bank=normal_arrays[other['image']].reshape(-1,384);begin=time.monotonic();d,idx=core.nearest(np.stack(qs),bank);match_seconds+=time.monotonic()-begin
        for q,dist,index in zip(qs,d,idx):
            dd=np.linalg.norm(bank.astype(float)-q.astype(float),axis=1);assert index==int(dd.argmin());max_error=max(max_error,abs(float(dist-dd.min())));sample_checks+=1
    for i,r in enumerate(req['test']):
        assert time.monotonic()-started<1200,'CPU preflight time cap exceeded';check_image(r);_,views,_,wh=geometry.load_views(root,r['image'],r['condition'])
        assert list(wh)==r['native_wh'] and [list(b) for b in geometry.boxes(*wh)]==r['boxes_native']
        for tile in r['tiles']:assert helper.view_hashes([views[tile]])[0]==r['view_sha256'][str(tile)];count+=1
        if (i+1)%640==0:print(json.dumps(dict(stage='test_RGB_views_checked',image_conditions=i+1,elapsed=time.monotonic()-started)),flush=True)
    assert 'torch' not in sys.modules
    out.mkdir(parents=True);save(out/'receipt.json',dict(status='PASS_CPU_SAMPLING_AND_REENCODING_PREFLIGHT',protocol_sha256=sha(stage/'protocol.json'),request_sha256=sha(stage/'request.json.gz'),
        source_sha256=p['source_sha256'],synthetic=core.checks(),normal_arrays_authenticated=12,reference_arrays_missing=len(missing_ref),reference_missing_ids=missing_ref,
        RGB_files=len(verified),verified_RGB_sha256=verified,pixel_views_checked=count,normal_real_query_checks=sample_checks,max_direct_NN_error=max_error,
        bounded_match_seconds=match_seconds,bounded_bank_rows=4096,production_bank_rows=131072,production_match_timing='NOT_MEASURED; do not claim exact linear scaling',
        vendor_source_files_verified=len(vendor),runtime={'numpy':np.__version__,'Pillow':PIL.__version__,'opencv':cv2.__version__},CPU_only=True,GPU_calls=0,encoder_calls=0,elapsed_seconds=time.monotonic()-started,
        limits='12 normal samples support interface/numerical checks only; they are not the K4 reference gallery and establish no defect performance. Test feature cache still missing.'))
    print(json.dumps(dict(status='PASS_CPU_PREFLIGHT',elapsed=time.monotonic()-started,views=count,real_queries=sample_checks)),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);s=a.add_subparsers(dest='mode',required=True);b=s.add_parser('plan')
    for n in ('repo','metadata','output'):b.add_argument('--'+n,type=Path,required=True)
    b=s.add_parser('preflight')
    for n in ('root','normal-root','stage','output'):b.add_argument('--'+n,type=Path,required=True)
    args=a.parse_args()
    if args.mode=='plan':plan(args.repo,args.metadata,args.output)
    else:preflight(args.root,args.normal_root,args.stage,args.output)
