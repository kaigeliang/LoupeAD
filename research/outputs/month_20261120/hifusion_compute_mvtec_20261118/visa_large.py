"""VisA large whole-image controls. Produces label-free scores; timing selection uses calibration images only."""
import os,sys,json,time,hashlib,argparse,subprocess,shutil
from pathlib import Path
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import numpy as np,cv2,torch
from PIL import Image
from torch.nn import functional as F
BASE=Path('/mnt/data/kaigeliang/hiad_course_20261117'); SRC=Path('/mnt/data/kaigeliang/p3_native_crop6_v1_20261023'); OUT=Path('/mnt/data/kaigeliang/hifusion_compute_match_20261118'); MF=BASE/'course_runtime/course_manifest.json'; DATA=BASE/'data'; sys.path.insert(0,str(SRC));import pilot_core as core,geometry
sys.path.insert(0,str(SRC/'assets/third_party/dinov2'));from dinov2.hub.backbones import dinov2_vits14
core.ROOT=OUT/'input'; EXPECT='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'; W=SRC/'assets/weights/dinov2_vits14_pretrain.pth'; BACK=SRC/'assets/third_party/AnomalyDINO/src/backbones.py'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def key(im):return hashlib.sha256(im.encode()).hexdigest()[:20]
def snap():
 return subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True).strip()
def encode(model,arr,raw=False):
 x=torch.from_numpy(np.stack(arr).transpose(0,3,1,2).copy()).cuda().float()/255
 x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
 with torch.inference_mode(): z=model.get_intermediate_layers(x)[0]; normalized=F.normalize(z,dim=-1)
 return z.cpu().numpy() if raw else normalized.cpu().numpy()
def rotate(arr,side):
 out=[]
 for angle in range(0,360,45):
  mat=cv2.getRotationMatrix2D((side/2,side/2),angle,1.)
  out.extend([v if angle==0 else cv2.warpAffine(v,mat,(side,side),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for v in arr])
 return out
def resized(im,side):
 with Image.open(DATA/im) as f:return np.asarray(f.convert('RGB').resize((side,side),Image.Resampling.BILINEAR))
def makebank(net,refs,side,kind):
 t=time.perf_counter();whole=[];local=[]
 for im in refs:
  if kind=='hi':
   w,h,_,_=core.load_views(im); whole.append(core.encode(net,rotate([w],448)).reshape(-1,384));local.append(core.encode(net,rotate(h,448)).reshape(-1,384))
  else:
   arr=resized(im,side); whole.append(np.concatenate([encode(net,[v]).reshape(-1,384) for v in rotate([arr],side)]))
 torch.cuda.synchronize(); return [torch.from_numpy(np.concatenate(x)).cuda() for x in ([whole,local] if kind=='hi' else [whole])],time.perf_counter()-t
def match(query,bank,shape):
 q=torch.from_numpy(np.asarray(query,np.float32).reshape(-1,384)).cuda();a=[]
 for block in q.split(256): a.append((1-(block@bank.T).max(1).values).clamp_min(0).cpu().numpy())
 return np.concatenate(a).reshape(shape)
def query(net,im,banks,side,kind):
 torch.cuda.synchronize(); start=time.perf_counter();w,hi,_,wh=core.load_views(im) if kind=='hi' else (resized(im,448),None,None,None)
 if kind!='hi' and side!=448:big=resized(im,side)
 prep=time.perf_counter(); raw=encode(net,[w],True);keep=geometry.foreground_mask(raw[0],BACK); qw=F.normalize(torch.from_numpy(raw),dim=-1).numpy();
 if kind=='hi':ql=core.encode(net,hi)
 elif side!=448: qbig=encode(net,[big])
 torch.cuda.synchronize(); enc=time.perf_counter();
 if kind=='hi':
  dw=match(qw,banks[0],(32,32))*keep;dl=match(ql,banks[1],(4,32,32)); result=.5*core.render_whole(dw)+.5*core.stitch(dl,wh,keep)
 else:
  q=qw if side==448 else qbig; n=side//14; mask=keep if side==448 else cv2.resize(keep.astype(np.uint8),(n,n),interpolation=cv2.INTER_NEAREST).astype(bool);d=match(q,banks[0],(n,n))*mask;result=core.render_whole(d)
 torch.cuda.synchronize(); end=time.perf_counter();return result,{'total':end-start,'decode_prepare':prep-start,'encode_and_mask':enc-prep,'match_project':end-enc}
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['smoke','benchmark','produce'],required=True);args=ap.parse_args();OUT.mkdir(exist_ok=True);assert sha(MF)==EXPECT and sha(W)=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9';m=json.loads(MF.read_text());full=BASE/'course_runtime/full_manifest.json';assert sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';hashes={x['image']:x['image_audit']['sha256'] for x in json.loads(full.read_text())['samples']}
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(20261023);np.random.seed(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.85)
 net=dinov2_vits14(pretrained=False);net.load_state_dict(torch.load(W,map_location='cpu',weights_only=True),strict=True);net.eval().requires_grad_(False).cuda();print('MODEL_READY',torch.cuda.get_device_name(),flush=True)
 if args.mode=='smoke':
  parity=[]
  for cls in m['classes']:
   cell=m['classes'][cls];refs=cell['seeds']['0']['4']['references'];ids=cell['seeds']['0']['4']['calibration'][:2]
   for im in refs+ids:assert sha(DATA/im)==hashes[im]
   bw,_=makebank(net,refs,448,'whole');bh,_=makebank(net,refs,448,'hi')
   for im in ids:
    w,_=query(net,im,bw,448,'whole');hi,_=query(net,im,bh,448,'hi'); p=OUT/'anchor'/cls/(key(im)+'.npz');z=np.load(p); assert z['image'].item()==im;ow=core.render_whole(z['W'][0,2]);oh=.5*ow+.5*core.stitch(z['H'][0,2],tuple(z['wh']),z['keep']);ew=float(abs(w-ow).max());eh=float(abs(hi-oh).max());assert max(ew,eh)<2e-5,(cls,im,ew,eh);parity.append({'class':cls,'image':im,'whole':ew,'hi':eh})
   del bw,bh;torch.cuda.empty_cache();print('SMOKE_CLASS',cls,flush=True)
  refs=m['classes']['candle']['seeds']['0']['4']['references'];big,_=makebank(net,refs,1008,'whole');x,t=query(net,m['classes']['candle']['seeds']['0']['4']['calibration'][0],big,1008,'whole');assert np.isfinite(x).all();save(OUT/'smoke.json',{'status':'PASS','source_sha256':sha(__file__),'manifest_sha256':EXPECT,'records':parity,'whole_max':max(x['whole'] for x in parity),'hi_max':max(x['hi'] for x in parity),'1008_bank_tokens':len(big[0]),'1008_normal_query':t,'peak_allocated':torch.cuda.max_memory_allocated(),'gpu':snap()});return
 assert json.loads((OUT/'smoke.json').read_text())['status']=='PASS'
 if args.mode=='benchmark':
  # Selection is predefined using normal-only calibration set, two categories, seed0 K4.
  timings={};snap_before=snap()
  for cls in ['candle','cashew']:
   cell=m['classes'][cls];refs=cell['seeds']['0']['4']['references'];ids=cell['seeds']['0']['4']['calibration'][:3]
   for im in refs+ids:assert sha(DATA/im)==hashes[im]
   for kind,side in [('hi',448),('whole',672),('whole',840),('whole',1008),('whole',1176)]:
    tag=f'{kind}_{side}';print('BENCH_START',cls,tag,flush=True)
    try:
     torch.cuda.reset_peak_memory_stats();banks,bt=makebank(net,refs,side,kind);query(net,ids[0],banks,side,kind); vals=[query(net,im,banks,side,kind)[1] for im in ids for _ in range(2)];timings.setdefault(tag,[]).append({'class':cls,'ids':ids,'build_s':bt,'tokens':[len(b) for b in banks],'times':vals,'peak_bytes':torch.cuda.max_memory_allocated()});del banks;torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
     torch.cuda.empty_cache();timings.setdefault(tag,[]).append({'class':cls,'status':'OOM'});print('BENCH_OOM',cls,tag,flush=True)
  def median(tag):return float(np.median([x['total'] for a in timings[tag] if 'times' in a for x in a['times']]))
  target=median('hi_448');valid=[n for n in [672,840,1008,1176] if len(timings.get('whole_'+str(n),[]))==2 and all('times' in x for x in timings['whole_'+str(n)])];assert 1008 in valid
  chosen=min(valid,key=lambda n:(abs(median('whole_'+str(n))-target),n));save(OUT/'selection.json',{'status':'FROZEN_BEFORE_TEST_SCORES','source_sha256':sha(__file__),'normal_only':True,'selection':'minimum absolute difference of pooled median end-to-end query latency versus HiFusion; ties choose smaller size; exclude OOM','candidates':[672,840,1008,1176],'classes':['candle','cashew'],'seeds':[0],'calibration_first_n_per_class':3,'repeats':2,'warmup':1,'target_seconds':target,'selected':chosen,'selected_seconds':median('whole_'+str(chosen)),'relative_error':(median('whole_'+str(chosen))-target)/target,'timings':timings,'gpu_before':snap_before,'gpu_after':snap()});return
 sel=json.loads((OUT/'selection.json').read_text());assert sel['status']=='FROZEN_BEFORE_TEST_SCORES';scales=sorted(set([1008,sel['selected']]));dest=OUT/'production';assert not dest.exists();dest.mkdir();t0=time.time();save(dest/'run.json',{'manifest_sha256':EXPECT,'selection_sha256':sha(OUT/'selection.json'),'producer_sha256':sha(__file__),'weight_sha256':sha(W),'gpu':snap(),'scales':scales,'foreground':'original whole448 raw token PCA; nearest resize support to large native patch grid before 448 bilinear projection','no_test_labels':True})
 for cls,cell in m['classes'].items():
  folder=dest/cls;folder.mkdir();ids=cell['seeds']['0']['4']['calibration']+cell['test'];assert len(ids)==len(set(ids));samples={};timing={}
  for seed in m['seeds']:
   refs=cell['seeds'][str(seed)]['4']['references'];assert len(refs)==4 and not set(refs)&set(ids)
   for im in refs:assert sha(DATA/im)==hashes[im]
   for side in scales:
    torch.cuda.reset_peak_memory_stats();banks,bt=makebank(net,refs,side,'whole');timing[f'{seed}_{side}']={'build_s':bt,'bank_tokens':len(banks[0]),'queries':[]};
    for i,im in enumerate(ids):
     if seed==0 and side==scales[0]:assert sha(DATA/im)==hashes[im]
     mp,t=query(net,im,banks,side,'whole');samples.setdefault(im,{})[f's{seed}_r{side}']=mp.astype(np.float32);timing[f'{seed}_{side}']['queries'].append(t)
     if i%40==0:print('PROGRESS',cls,seed,side,i+1,len(ids),flush=True)
    timing[f'{seed}_{side}']['peak_bytes']=torch.cuda.max_memory_allocated();del banks;torch.cuda.empty_cache()
  for im,arrays in samples.items():np.savez_compressed(folder/(key(im)+'.npz'),image=np.array(im),**arrays)
  save(folder/'complete.json',{'class':cls,'ids':ids,'timing':timing,'elapsed_s':time.time()-t0});print('CLASS_COMPLETE',cls,flush=True)
 save(dest/'complete.json',{'status':'SCORES_SEALED','manifest_sha256':EXPECT,'selection_sha256':sha(OUT/'selection.json'),'classes':list(m['classes']),'elapsed_s':time.time()-t0,'gpu_after':snap()})
if __name__=='__main__':main()
