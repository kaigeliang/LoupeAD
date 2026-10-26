"""CPU normal-witness qualification: score pixels, then seal decision-only vetoes.

score uses authenticated RGB and normal galleries only. decide uses normal
fit/calibration and frozen HF decisions; GT is reserved for the evaluator.
"""
import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,gzip,hashlib,importlib.util,json,resource,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
import rgb_witness_core as core

ARMS=('HI_ALIGN_3','LO_ALIGN_3','HI_FIXED_3','HI_ALIGN_1','HI_SHUFFLE_3')
FAMILY={'HI_ALIGN_3':'HI_ALIGN','LO_ALIGN_3':'LO_ALIGN','HI_FIXED_3':'HI_FIXED','HI_ALIGN_1':'HI_ALIGN','HI_SHUFFLE_3':'HI_SHUFFLE'}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def save(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']
def lines(p):
    with gzip.open(p,'rt') as f:return [json.loads(s) for s in f]
def gzwrite(p,rr):
    with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:
        for r in rr:f.write((json.dumps(r,separators=(',',':'))+'\n').encode())

def score(root,parent,request,out):
    assert not out.exists();started=time.monotonic();req=read(request)
    assert sha(__file__)==req['source_sha256']['run_rgb_witness_verifier.py']
    assert sha(Path(core.__file__))==req['source_sha256']['rgb_witness_core.py']
    for n,h in req['root_pins'].items():assert sha(root/n)==h
    assert sha(parent/'rgb_context_probe.py')==req['parent_source_sha256']
    assert sha(parent/'output/receipt.json')==req['parent_receipt_sha256']
    parent_receipt=read(parent/'output/receipt.json');producer=module('sealed_rgb_probe',parent/'rgb_context_probe.py');geometry=module('sealed_geometry',root/'geometry.py')
    synthetic=core.checks();out.mkdir(parents=True);save(out/'synthetic_checks.json',synthetic)
    verified={};all_counts=collections.Counter();cache={};gallery=None
    def guard():
        assert time.monotonic()-started<1800,'CPU wall budget exceeded'
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<2147483648,'RSS budget exceeded'
    def views(image,condition):
        path=root/'assets/rgb'/image
        if image not in verified:
            h=sha(path);assert h==req['rgb_sha256'][image];verified[image]=h
        with Image.open(path) as im:original=np.asarray(im.convert('RGB'))
        stressed=Image.fromarray(geometry.stress_rgb(original,condition))
        return {1:np.asarray(stressed.resize((448,448),Image.Resampling.BILINEAR)),2:np.asarray(stressed.resize((896,896),Image.Resampling.BILINEAR))}
    def score_rows(cls,item,rr,destination):
        grouped=collections.defaultdict(list)
        for r in rr:grouped[r['image'],r['condition']].append(r)
        ordered=[];contexts=[]
        for (image,condition),qs in sorted(grouped.items()):
            guard();rgb=cache.get(image) if condition=='clean' else None
            if rgb is None:rgb=views(image,condition)
            c,_,_=producer.describe(rgb[1],[r['peak_xy'] for r in qs]);contexts.append(c);ordered.extend(qs)
        all_context=np.concatenate(contexts);nn=[]
        for offset in range(0,len(ordered),32):
            qs=ordered[offset:offset+32];excluded=[item['fit_images'].index(r['image']) if r['role']=='normal_fit' else -1 for r in qs]
            ids,_=producer.best_by_image(all_context[offset:offset+32],gallery,excluded);nn.extend(ids.tolist())
        del all_context,contexts
        current=None;qrgb=None;result=[]
        for number,(r,indices) in enumerate(zip(ordered,nn)):
            if number%50==0:guard()
            k=(r['image'],r['condition'])
            if k!=current:
                qrgb=cache.get(k[0]) if k[1]=='clean' else None
                if qrgb is None:qrgb=views(*k)
                current=k
            q={f:core.crop(qrgb[f],tuple(f*v for v in r['peak_xy']),56*f) for f in (1,2)}
            evidence={n:[] for n in ('HI_ALIGN','LO_ALIGN','HI_FIXED','HI_SHUFFLE')};witnesses=[]
            for index in indices:
                image=item['fit_images'][index//1024];cell=index%1024;xy=(7+14*(cell%32),7+14*(cell//32));n=cache[image]
                low,_=core.registration(q[1],core.crop(n[1],xy,56,7),1)
                high,fixed=core.registration(q[2],core.crop(n[2],(2*xy[0],2*xy[1]),112,14),2)
                shuffle_cell=int(permutation[cell]);sxy=(7+14*(shuffle_cell%32),7+14*(shuffle_cell//32))
                dx,dy=high['offset_xy'];spatch=core.crop(n[2],(2*sxy[0]+dx,2*sxy[1]+dy),112)
                shuffled=core.measure(q[2],spatch,core.mask(112),np.array(high['gain']),np.array(high['bias']))
                for family,values in [('HI_ALIGN',high),('LO_ALIGN',low),('HI_FIXED',fixed)]:evidence[family].append([values['context'],values['center']])
                evidence['HI_SHUFFLE'].append([high['context'],shuffled['center']])
                witnesses.append(dict(image=image,xy=list(xy),hi_offset=high['offset_xy'],lo_offset=low['offset_xy']))
            result.append(dict(**r,evidence=evidence,witnesses=witnesses));all_counts[r['role']]+=1
        gzwrite(destination,result)
        print(json.dumps(dict(stage=destination.name,class_name=cls,rows=len(result),elapsed=time.monotonic()-started)),flush=True)
    # All normal preflight passes before any test pixel scoring.
    for role_stage in ('normal','test'):
        for cls,item in sorted(req['classes'].items()):
            guard();path=parent/'output/galleries'/(cls+'.npz');assert sha(path)==parent_receipt['gallery'][cls]['sha256']
            with np.load(path) as loaded:gallery=loaded['context'];permutation=loaded['permutation']
            cache={image:views(image,'clean') for image in item['fit_images']}
            rr=[r for r in item['queries'] if (r['role']=='test')==(role_stage=='test')]
            score_rows(cls,item,rr,out/(cls+'_'+role_stage+'.jsonl.gz'));cache={};gallery=None
        if role_stage=='normal':
            nr=[]
            for path in sorted(out.glob('*_normal.jsonl.gz')):nr.extend(lines(path))
            fitted=fit_normal(nr)
            save(out/'normal_preflight.json',dict(status='PASS_ALL_NORMAL_WITNESS_PREFLIGHT',groups=len(fitted),normal_rows=len(nr),test_rows=0,GT_read=False,synthetic=synthetic,normal_fit_calibration=fitted))
    assert sum(all_counts.values())==13478 and all_counts['test']==11671
    assert not any(n in sys.modules for n in ('torch','cupy'))
    save(out/'receipt.json',dict(status='SEALED_CPU_REGISTERED_WITNESS_EVIDENCE',source_sha256=req['source_sha256'],request_sha256=sha(request),
        counts=dict(all_counts),RGB_files=len(verified),verified_rgb_sha256=verified,wall_seconds=time.monotonic()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,encoder_calls=0,GT_read=False,
        artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))

def fit_normal(rr):
    by=collections.defaultdict(list)
    for r in rr:by[(r['class_name'],r['seed'])].append(r)
    fitted={}
    for (cls,seed),rows in sorted(by.items()):
        images=collections.defaultdict(list)
        for r in rows:images[r['role'],r['image']].append(r)
        fit=[v for (role,image),v in sorted(images.items()) if role=='normal_fit'];cal=[v for (role,image),v in sorted(images.items()) if role=='normal_threshold']
        assert len(fit)==len(cal)==50
        scales={}
        for family in ('HI_ALIGN','LO_ALIGN','HI_FIXED','HI_SHUFFLE'):
            # Each fit image contributes once, including all its positive blobs when present.
            med=[float(np.median([max(min(r['evidence'][family][i][j] for i in range(5)) for r in img) for img in fit])) for j in (0,1)]
            assert all(np.isfinite(v) and v>1e-8 for v in med),'Degenerate normal scale: stop'
            scales[family]=med
        thresholds={};calibration={}
        for arm in ARMS:
            vals=[max(normality(r,arm,scales) for r in img) for img in cal]
            thresholds[arm]=float(sorted(vals)[12]);calibration[arm]=vals
        fitted[f'{cls}_s{seed}']=dict(scales=scales,thresholds=thresholds,calibration=calibration,
            normal_fit=[image for role,image in sorted(images) if role=='normal_fit'],normal_threshold=[image for role,image in sorted(images) if role=='normal_threshold'])
    return fitted

def normality(row,arm,scales):
    family=FAMILY[arm];s=scales[family]
    witness=sorted(max(x[0]/s[0],x[1]/s[1]) for x in row['evidence'][family])
    return float(witness[0 if arm=='HI_ALIGN_1' else 2])

def decide(repo,stage,out):
    assert not out.exists();p=read(stage/'protocol.json');scored=stage/'evidence';receipt=read(scored/'receipt.json')
    assert receipt['request_sha256']==sha(stage/'request.json.gz')
    for n,h in receipt['artifacts'].items():assert sha(scored/n)==h,n
    for n,h in p['source_sha256'].items():assert sha(repo/'scripts/research'/n)==h,n
    for n,h in p['input_sha256'].items():assert sha(repo/n)==h,n
    normal=[];test=[]
    for path in sorted(scored.glob('*_normal.jsonl.gz')):normal.extend(lines(path))
    for path in sorted(scored.glob('*_test.jsonl.gz')):test.extend(lines(path))
    fitted=fit_normal(normal);assert fitted==read(scored/'normal_preflight.json')['normal_fit_calibration']
    by=collections.defaultdict(list)
    for r in test:by[key(r)].append(r)
    records=[]
    for row in lines(repo/'research/outputs/multiscale_region_v1/prediction/predictions.jsonl.gz'):
        k=key(row);g=fitted[f'{k[0]}_s{k[1]}'];rr=by.get(k,[]);hf=row['decisions']['HF'];dec={'HF':hf};values={};accepted={}
        for arm in ARMS:
            val=max(normality(r,arm,g['scales']) for r in rr) if rr else None
            ok=val is not None and val<=g['thresholds'][arm]
            values[arm]=val;accepted[arm]=ok;dec[arm]=hf and not ok
            assert (hf or not dec[arm]) and (rr or dec[arm]==hf)
        records.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],blob_count=len(rr),
                            normality=values,normal_support=accepted,decisions=dec))
    assert len(records)==11520 and sum(bool(r['blob_count']) for r in records)==6469
    out.mkdir(parents=True);save(out/'normal_fit_calibration.json',fitted);gzwrite(out/'predictions.jsonl.gz',records)
    save(out/'receipt.json',dict(status='SEALED_DECISION_ONLY_NORMAL_WITNESS_VETO',protocol_sha256=sha(stage/'protocol.json'),evidence_receipt_sha256=sha(scored/'receipt.json'),
        rows=11520,arms=['HF']+list(ARMS),no_blob_HF_decision_fallback=5051,HF_threshold_unchanged=True,GT_read=False,GPU_calls=0,
        artifacts={x.name:sha(x) for x in out.iterdir()}))
    print(json.dumps(dict(rows=11520,veto_counts={a:sum(r['decisions']['HF'] and not r['decisions'][a] for r in records) for a in ARMS}),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('score')
    for n in ('root','parent','request','output'):a.add_argument('--'+n,type=Path,required=True)
    a=sub.add_parser('decide')
    for n in ('repo','stage','output'):a.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.mode=='score':score(a.root,a.parent,a.request,a.output)
    else:decide(a.repo,a.stage,a.output)
