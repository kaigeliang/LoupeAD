"""Label-free VisA12 WRN matched-capacity factorial, all K shared."""
import os,sys,json,time,hashlib,shutil,argparse,importlib.util
from pathlib import Path
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import cv2,numpy as np,torch
P=Path.home()/'projects/related_baselines_setup_20261117';OUT=P/'hifusion_wrn_visa_factorial_20261118';SRC=Path.home()/'runs/visa12_shot_comparison_20261116/source';sys.path.insert(0,str(SRC));import pilot_core as core
spec=importlib.util.spec_from_file_location('wrn',P/'mvtec_crop_retrieval_20261118/produce.py');wrn=importlib.util.module_from_spec(spec);spec.loader.exec_module(wrn)
M=P/'course_runtime/course_manifest.json';FULL=Path.home()/'runs/visa12_shot_comparison_20261116/inputs/full_manifest.json';HASH='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';WEIGHT=P/'weights/torch-hub/hub/checkpoints/wide_resnet50_2-95faca4d.pth'
assert core.sha(M)==HASH and core.sha(FULL)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c' and core.sha(WEIGHT)=='95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8'
m=json.loads(M.read_text());aud={x['image']:x['image_audit']['sha256'] for x in json.loads(FULL.read_text())['samples']};core.ROOT=SRC;rgb=SRC/'assets/rgb'
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args();OUT.mkdir(exist_ok=True);d=OUT/('smoke_v2' if args.smoke else 'production');assert not d.exists();
if not args.smoke:assert json.loads((OUT/'smoke_v2/receipt.json').read_text())['status']=='PASS'
d.mkdir();torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.35);net=wrn.setup();start=time.monotonic();parity=[];counts=[]
core.save(d/'protocol.json',{'manifest_sha256':HASH,'weight_sha256':core.sha(WEIGHT),'producer_sha256':core.sha(__file__),'wrn_source_sha256':core.sha(P/'mvtec_crop_retrieval_20261118/produce.py'),'core_sha256':core.sha(SRC/'pilot_core.py'),'tokens_per_ref':784,'descriptor':'WRN50-2 layer2+3 1536, 28x28, FP32 euclidean, no normalization, rotation or foreground mask','gpu':core.resource(),'mode':'normal-only-smoke' if args.smoke else 'sealed scores without GT'})
for cls,v in m['classes'].items():
 assert shutil.disk_usage(d).free>15*1024**3 and time.monotonic()-start<12*3600
 refs=sorted({r for s in m['seeds'] for r in v['seeds'][str(s)]['8']['references']});banks={};bt=time.monotonic()
 for r in refs:
  assert core.sha(rgb/r)==aud[r];w,_,lo,_=core.load_views(r);fw=wrn.encode(net,[w]).reshape(784,1536);fl=wrn.encode(net,lo).reshape(4,28,28,1536);sample=fl[:,::2,::2,:].reshape(784,1536);banks[r]=(fw.contiguous(),sample.contiguous())
 folder=d/cls;folder.mkdir();cal=v['seeds']['0']['4']['calibration'];ids=cal[:2] if args.smoke else cal+v['test'];assert len(ids)==len(set(ids));core.save(folder/'index.json',{'ids':ids,'refs':{str(s):{str(k):v['seeds'][str(s)][str(k)]['references'] for k in m['shots']} for s in m['seeds']}})
 st=time.monotonic();enc=0.;match=0.
 for i,im in enumerate(ids):
  assert core.sha(rgb/im)==aud[im];torch.cuda.synchronize();t=time.monotonic();w,_,lo,wh=core.load_views(im);qw=wrn.encode(net,[w]).flatten(0,1);ql=wrn.encode(net,lo).flatten(0,1);torch.cuda.synchronize();enc+=time.monotonic()-t;t=time.monotonic();dist={}
  for r,(bw,bl) in banks.items():dist[r]=[wrn.nearest(qw,bw).reshape(28,28).cpu().numpy(),wrn.nearest(qw,bl).reshape(28,28).cpu().numpy(),wrn.nearest(ql,bw).reshape(4,28,28).cpu().numpy(),wrn.nearest(ql,bl).reshape(4,28,28).cpu().numpy()]
  results=[np.empty((4,3,28,28),np.float32),np.empty((4,3,28,28),np.float32),np.empty((4,3,4,28,28),np.float32),np.empty((4,3,4,28,28),np.float32)]
  for ki,k in enumerate(m['shots']):
   for si,s in enumerate(m['seeds']):
    chosen=v['seeds'][str(s)][str(k)]['references'];assert len(chosen)==k and not set(chosen)&set(cal+v['test'])
    for a in range(4):results[a][ki,si]=np.minimum.reduce([dist[r][a] for r in chosen])
    if args.smoke:
     cat=torch.cat([banks[r][0] for r in chosen]);anchor=wrn.nearest(qw,cat).reshape(28,28).cpu().numpy();err=float(np.abs(anchor-results[0][ki,si]).max());assert err<2e-5,(cls,k,s,err);parity.append({'class':cls,'image':im,'seed':s,'k':k,'whole_min_vs_concat_max_abs':err,'bank_per_reference_tokens':784,'combined_tokens':len(cat)});del cat
  assert all(np.isfinite(a).all() and a.min()>=0 for a in results)
  if args.smoke:
   chosen=v['seeds']['0']['4']['references']
   for ai,q,bi in ((1,qw,1),(2,ql,0),(3,ql,1)):
    cat=torch.cat([banks[r][bi] for r in chosen]);direct=wrn.nearest(q,cat).reshape(results[ai][2,0].shape).cpu().numpy();err=float(np.abs(direct-results[ai][2,0]).max());assert err<2e-5,(cls,im,ai,err);del cat
  torch.cuda.synchronize();match+=time.monotonic()-t
  if not args.smoke:
   key=hashlib.sha256(im.encode()).hexdigest()[:20];np.savez_compressed(folder/(key+'.npz'),image=np.array(im),wh=np.array(wh),q00=results[0],q01=results[1],q10=results[2],q11=results[3])
  if i%25==0:print('PROGRESS',cls,i+1,len(ids),flush=True)
 counts.append({'class':cls,'images':len(ids),'reference_union':len(refs),'bank_seconds':st-bt,'encode_seconds':enc,'match_seconds':match});core.save(d/'progress.json',{'classes':len(counts),'last':cls,'elapsed':time.monotonic()-start});print('CLASS_COMPLETE',cls,flush=True);del banks;torch.cuda.empty_cache()
if args.smoke:
 assert len(parity)==12*2*4*3;core.save(d/'receipt.json',{'status':'PASS','records':parity,'max_error':max(x['whole_min_vs_concat_max_abs'] for x in parity),'all_four_finite':True,'tokens_per_reference':784})
else:core.save(d/'complete.json',{'status':'SCORES_SEALED','manifest_sha256':HASH,'source_sha256':core.sha(__file__),'counts':counts,'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
print('PRODUCER_DONE',flush=True)
