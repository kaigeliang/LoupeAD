"""Frozen one-off CPU qualification and costing driver; no thresholds or test predictions."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,math,platform,resource,sys,time
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')
def check(ok,msg):
    if not ok:raise ValueError(msg)
def stat():
    return {'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'host':platform.node(),'python':sys.version,'numpy':np.__version__,'cpu_model':next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'load':os.getloadavg(),'threads':len(list(Path('/proc/self/task').iterdir())),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
p=argparse.ArgumentParser();p.add_argument('--stage',choices=['normal','source','benchmark'],required=True);p.add_argument('--protocol',required=True);p.add_argument('--protocol-sha256',required=True);p.add_argument('--normal-bundle',required=True);p.add_argument('--source-root');p.add_argument('--repo-root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
check(sha(a.protocol)==a.protocol_sha256,'protocol SHA');protocol=read(a.protocol);bundle_path=Path(a.normal_bundle)
check(sha(bundle_path)==protocol['normal_bundle_sha256'],'bundle SHA');bundle=read(bundle_path)
root=Path(a.repo_root);manifest=read(root/protocol['feature_export']['sources']['manifest']['path'])
check(sha(root/protocol['feature_export']['sources']['manifest']['path'])==protocol['feature_export']['sources']['manifest']['sha256'],'manifest SHA')
fit={r['image_id']:r for r in bundle['images'] if r['role']=='normal_fit'}
expected={i:c for c in protocol['scope']['classes'] for i in manifest['classes'][c]['normal_fit']}
check(set(fit)==set(expected) and len(fit)==300,'300 fit membership')
for i,r in fit.items():check(r['condition']=='clean' and r['class_name']==expected[i] and r['source_image_file_sha256']==protocol['source_image_sha256'][i],'fit/source identity')
out=Path(a.output);check(not out.exists(),'output exists');out.mkdir(parents=True)
start=time.monotonic();before=stat();records=[]
sys.path.insert(0,str(root/'scripts/research'))
if a.stage=='normal':
    for i,r in sorted(fit.items()):
        d=r['H'];path=bundle_path.parent/d['path'];check(path.resolve().is_relative_to(bundle_path.parent.resolve()),'feature path')
        check(sha(path)==d['sha256'] and path.stat().st_size==d['bytes'],'H file SHA/bytes')
        x=np.load(path,mmap_mode='r',allow_pickle=False)
        check(x.shape==(4,32,32,384) and x.dtype==np.float32 and x.flags.c_contiguous,'H header')
        check(hashlib.sha256(x.tobytes()).hexdigest()==d['payload_sha256'],'H payload SHA')
        check(np.isfinite(x).all(),'H finite');error=float(np.abs(np.linalg.norm(x.astype(np.float64),axis=-1)-1).max());check(error<=2e-5,'H normalization')
        records.append({'image_id':i,'file_sha256':d['sha256'],'payload_sha256':d['payload_sha256'],'bytes':d['bytes'],'max_unit_norm_error':error,'source_RGB_sha256':r['source_image_file_sha256']})
        if len(records)%50==0:print(json.dumps({'stage':a.stage,'completed':len(records)}),flush=True)
        del x
elif a.stage=='source':
    import export_context_normal_features as exporter
    ctx=exporter.load_context(Path(a.protocol),a.protocol_sha256,root,Path(a.source_root));helper=exporter.frozen_helper();geom=exporter.geometry_module(ctx,helper)
    views={r['image_id']:r for r in read(bundle_path.parent/'view_hashes_H.json')};geometry={r['image_id']:r for r in read(bundle_path.parent/'token_geometry.json')['images']}
    check(sha(bundle_path.parent/'view_hashes_H.json')==bundle['lineage']['view_hash_manifest_sha256_by_branch']['H'],'normal view manifest')
    check(sha(bundle_path.parent/'token_geometry.json')==bundle['lineage']['token_geometry_manifest_sha256'],'normal geometry manifest')
    for i,r in sorted(fit.items()):
        rgb=exporter.read_rgb(ctx,i,r['source_image_file_sha256']);_,observed=exporter.h_views(rgb,'clean',geom)
        exporter.compare_baseline_geometry(observed,{'geometry':geometry[i],'views':views[i]['view_payload_sha256']})
        records.append({'image_id':i,'source_RGB_sha256':r['source_image_file_sha256'],'geometry_sha256':observed['geometry_sha256'],'view_payload_sha256':observed['view_payload_sha256']})
        if len(records)%50==0:print(json.dumps({'stage':a.stage,'completed':len(records)}),flush=True)
else:
    import context_normal_core as core
    check(sha(root/'scripts/research/context_normal_core.py')==protocol['runner_source_sha256']['context_normal_core.py'],'core source')
    groups=core.exclusion_group_ids(list(fit.values()),protocol['known_source_groups'])
    perms=core.build_permutations((c,i,3136) for i,c in expected.items())
    cells=np.array([(tile,row,col) for tile in range(4) for row in (2,11,20,29) for col in (2,29)],np.int32)
    for cls in protocol['scope']['classes']:
        t=time.monotonic();donors=[]
        for i in sorted(manifest['classes'][cls]['normal_fit']):
            r=fit[i];path=bundle_path.parent/r['H']['path'];check(sha(path)==r['H']['sha256'],'benchmark H identity')
            x=np.load(path,mmap_mode='r',allow_pickle=False);tokens=core.describe_tokens(x)
            check(all(z not in ('nonfinite_input','nonfinite_computation','nonunit_center','nonunit_ring_token') for z in tokens.reasons),'invalid descriptor')
            donors.append(core.DonorImage(i,groups[i],tokens,perms[(cls,i)]))
        build_seconds=time.monotonic()-t
        query_id=sorted(manifest['classes'][cls]['normal_fit'])[0]
        query=core.describe_tokens(np.load(bundle_path.parent/fit[query_id]['H']['path'],mmap_mode='r',allow_pickle=False),cells)
        for repeat in range(2):
            for arm,mode in [('CenterNormal','center'),('ContextNormal','context'),('ShuffledPair','shuffled')]:
                t=time.monotonic();m=core.search_two(query,donors,mode=mode,exclude_group=groups[query_id],q_chunk=32);seconds=time.monotonic()-t
                check(m.valid.all(),'benchmark valid queries');check(all(len(d)==2 and all(x['group_id']!=groups[query_id] for x in d) for d in m.donors),'benchmark LOIO exclusion')
                record={'class_name':cls,'query_id':query_id,'arm':arm,'repeat':repeat,'queries':32,'donor_images':sum(d.group_id!=groups[query_id] for d in donors),'donor_groups':len({d.group_id for d in donors if d.group_id!=groups[query_id]}),'seconds':seconds,'class_descriptor_build_seconds':build_seconds,'match_digest':hashlib.sha256(json.dumps(m.to_dict(),sort_keys=True,allow_nan=False).encode()).hexdigest(),'peak_rss_bytes':stat()['peak_rss_bytes']}
                records.append(record);print(json.dumps(record),flush=True)
        del donors,query,tokens,x,m
check('torch' not in sys.modules,'torch imported');after=stat();check(after['threads']==1,'extra CPU threads')
write(out/'records.json',records)
write(out/'receipt.json',{'status':'PASS_CPU_'+a.stage.upper(),'stage':a.stage,'protocol_sha256':a.protocol_sha256,'driver_sha256':sha(__file__),'normal_bundle_sha256':sha(bundle_path),'before':before,'after':after,'seconds':time.monotonic()-start,'records':len(records),'records_sha256':sha(out/'records.json'),'encoder_imported':False,'encoder_forwards':0,'GPU_jobs':0,'thresholds_fitted':False,'test_predictions':False,'GT_read':False})
