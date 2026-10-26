"""Score all normal image peaks using the sealed CPU RGB gallery and scorer.

Peak coordinates come from authenticated prior normal readouts, or the prior
highest-peak blob when present. No raw maps, encoder, test RGB or GT are read.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,gzip,hashlib,importlib.util,json,resource,sys,time
from pathlib import Path
import numpy as np
from PIL import Image


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def save(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')


def run(root,parent,request_path,out):
    started=time.monotonic();assert not out.exists();req=read(request_path)
    assert sha(__file__)==req['source_sha256']
    assert sha(parent/'rgb_context_probe.py')==req['parent_source_sha256']
    assert sha(parent/'output/receipt.json')==req['parent_receipt_sha256']
    for n,h in req['root_pins'].items():assert sha(root/n)==h,n
    producer=module('frozen_rgb',parent/'rgb_context_probe.py');geometry=module('frozen_geom',root/'geometry.py')
    import cv2
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    pr=read(parent/'output/receipt.json');old={(r['class_name'],r['seed'],r['image'],r['blob_id']):r for r in read(parent/'output/normal_scores.json')}
    all_scores=[];checked_rgb={};max_parity=0.;parity_rows=0
    for cls,item in sorted(req['classes'].items()):
        path=parent/'output/galleries'/(cls+'.npz');assert sha(path)==pr['gallery'][cls]['sha256']
        with np.load(path) as f:bank={n:f[n] for n in f.files}
        qrows=[];cs=[];ws=[];zs=[]
        for image in sorted({r['image'] for r in item['queries']}):
            assert time.monotonic()-started<600
            rgb_path=root/'assets/rgb'/image;h=sha(rgb_path);assert h==req['rgb_sha256'][image];checked_rgb[image]=h
            with Image.open(rgb_path) as f:rgb=np.asarray(f.convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
            rr=[r for r in item['queries'] if r['image']==image]
            c,w,z=producer.describe(rgb,[r['peak_xy'] for r in rr]);qrows.extend(rr);cs.append(c);ws.append(w);zs.append(z)
        cs,ws,zs=map(np.concatenate,(cs,ws,zs))
        for offset in range(0,len(qrows),32):
            rr=qrows[offset:offset+32];c,w,z=cs[offset:offset+32],ws[offset:offset+32],zs[offset:offset+32]
            excluded=[item['fit_images'].index(r['image']) if r['role']=='normal_fit' else -1 for r in rr]
            ic,dc=producer.best_by_image(c,bank['context'],excluded);iw,dw=producer.best_by_image(w,bank['whole'],excluded)
            rc=producer.residual(z,bank['center'],ic).min(axis=1);rw=producer.residual(z,bank['center'],iw).min(axis=1)
            si=ic//1024*1024+bank['permutation'][ic%1024];rs=producer.residual(z,bank['center'],si).min(axis=1)
            for j,r in enumerate(rr):
                values=dict(CTX_RESID=float(rc[j]),FULL_RESID=float(rw[j]),SHUFFLED_RESID=float(rs[j]))
                if r['has_pixel_support']:
                    original=old[(cls,r['seed'],r['image'],r['blob_id'])]['scores']
                    error=max(abs(values[n]-original[n]) for n in values);assert error<2e-5
                    max_parity=max(max_parity,error);parity_rows+=1
                all_scores.append(dict(**r,rgb=values))
        del bank
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<2147483648
        print(json.dumps(dict(class_name=cls,rows=len(qrows),elapsed=time.monotonic()-started)),flush=True)
    assert len(all_scores)==1800 and parity_rows==59
    assert not any(n in sys.modules for n in ('torch','cupy'))
    out.mkdir(parents=True)
    with gzip.GzipFile(filename=str(out/'normal_peaks.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(all_scores,separators=(',',':')).encode())
    save(out/'receipt.json',dict(status='COMPLETE_NORMAL_ONLY_RGB_EXTENSION',source_sha256=sha(__file__),request_sha256=sha(request_path),
        normal_fit_rows=900,normal_threshold_rows=900,RGB_originals=len(checked_rgb),verified_rgb=checked_rgb,
        existing_positive_rows_replayed=parity_rows,max_replay_error=max_parity,
        normal_peak_source='sealed normal_readouts singleton boxes; cached top blob for existing positives',
        wall_seconds=time.monotonic()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,encoder_calls=0,test_rows_scored=0,GT_read=False,
        artifacts={'normal_peaks.json.gz':sha(out/'normal_peaks.json.gz')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','parent','request','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.root,a.parent,a.request,a.output)
