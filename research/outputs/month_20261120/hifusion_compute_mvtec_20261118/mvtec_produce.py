"""Label-free Lo crop query/reference factorial; smoke then isolated full stages."""
import os,sys,json,hashlib,time,shutil,argparse
from pathlib import Path
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import numpy as np,cv2,torch
from torch.nn import functional as F
home=Path.home();parent=home/'projects/related_baselines_setup_20261117';runtime=parent/'course_runtime';origin=home/'runs/visa12_shot_comparison_20261116';src=origin/'source';rgb=src/'assets/rgb';sys.path.insert(0,str(src));import pilot_core as core
COURSE=parent/'mvtec_course_20261118';ROOT=parent/'mvtec_factorial_20261118';mf=COURSE/'manifest.json';old=COURSE/'hifusion_native_grids';weight=src/'assets/weights/dinov2_vits14_pretrain.pth';EXPECTED=json.loads((COURSE/'frozen_receipt.json').read_text())['manifest_sha256'];rgb=COURSE/'core_input/assets/rgb'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def save(p,o):
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
assert sha(mf)==EXPECTED and sha(COURSE/'image_hashes.json')==json.loads((COURSE/'frozen_receipt.json').read_text())['hashes_sha256'];assert sha(weight)=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9';assert json.loads((old/'complete.json').read_text())['manifest_sha256']==EXPECTED
m=json.loads(mf.read_text());hashes=json.loads((COURSE/'image_hashes.json').read_text());a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--k',type=int,choices=[1,2,4,8],default=4);args=a.parse_args();ROOT.mkdir(exist_ok=True)
if not args.smoke:
 receipt=ROOT/'smoke/receipt.json';assert receipt.exists() and json.loads(receipt.read_text())['status']=='PASS','SMOKE_REQUIRED'
 if args.k!=4:assert (ROOT/'k4/complete.json').exists(),'K4_MUST_SEAL_FIRST'
out=ROOT/('smoke' if args.smoke else f'k{args.k}');assert not out.exists(),out;out.mkdir();assert shutil.disk_usage(ROOT).free>30*1024**3
sys.path.insert(0,str(src/'assets/third_party/dinov2'));from dinov2.hub.backbones import dinov2_vits14
torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(20261023);np.random.seed(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True);assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.18)
net=dinov2_vits14(pretrained=False);net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);net=net.eval().requires_grad_(False).cuda();core.ROOT=COURSE/'core_input'
save(out/'protocol.json',{'manifest_sha256':EXPECTED,'producer_sha256':sha(Path(__file__)),'weight_sha256':sha(weight),'core_sha256':sha(src/'pilot_core.py'),'original_grid_seal_sha256':sha(old/'complete.json'),'scope':'15 classes 2 calibration images K4' if args.smoke else f'15 classes K{args.k} seeds0/1/2 full cal+test','factorial':['whole_query_whole_reference','whole_query_Lo_reference','Lo_query_whole_reference','Lo_query_Lo_reference'],'common_branch':'original sealed W full bank','sample':'each Lo crop keep tokens even row and even column; all 8 rotations','tokens_per_reference_each_arm':8192,'q_tokens_whole':1024,'q_tokens_Lo':4096,'normalisation':'original frozen cosine','save_gt':False,'gpu_name':torch.cuda.get_device_name(0)})
verified=set();parity=[];counts=[];t0=time.monotonic()
def check(im):
 if im not in verified:assert sha(rgb/im)==hashes[im],('INPUT_HASH',im);verified.add(im)
def rotate(vs):
 ret=[]
 for angle in range(0,360,45):
  mat=cv2.getRotationMatrix2D((224,224),angle,1.);ret.extend(v if angle==0 else cv2.warpAffine(v,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for v in vs)
 return ret
for cls,v in m['classes'].items():
 assert time.monotonic()-t0<7*86400 and shutil.disk_usage(ROOT).free>25*1024**3
 k=4 if args.smoke else args.k;refs=sorted({r for s in m['seeds'] for r in v['seeds'][str(s)][str(k)]['references']});banks={};bt=time.monotonic()
 for ref in refs:
  check(ref);w,_,lo,_=core.load_views(ref);fw=core.encode(net,rotate([w])).reshape(-1,384);fl=core.encode(net,rotate(lo)).reshape(8,4,32,32,384);assert fw.shape==(8192,384) and fl.shape==(8,4,32,32,384)
  sampled=np.ascontiguousarray(fl[:,:,::2,::2,:].reshape(-1,384));assert sampled.shape==(8192,384)
  banks[ref]=(torch.from_numpy(fw).cuda(),torch.from_numpy(sampled).cuda(),torch.from_numpy(np.ascontiguousarray(fl.reshape(-1,384))).cuda() if args.smoke else None)
 cdir=out/cls;cdir.mkdir();cal=v['seeds']['0']['1']['calibration'];ids=cal[:2] if args.smoke else cal+v['test'];assert len(ids)==len(set(ids))
 save(cdir/'index.json',{'class':cls,'k':k,'ids':ids,'references':{str(s):v['seeds'][str(s)][str(k)]['references'] for s in m['seeds']},'unique_reference_count':len(refs)})
 st=time.monotonic();encoding=0.;matching=0.
 for i,im in enumerate(ids):
  check(im);p=old/cls/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz');z=np.load(p,allow_pickle=False);assert z['image'].item()==im;keep=z['keep'];ki=m['shots'].index(k)
  torch.cuda.synchronize();tick=time.monotonic();w,_,lo,wh=core.load_views(im);assert tuple(z['wh'])==tuple(wh);qw=core.encode(net,[w]);ql=core.encode(net,lo);torch.cuda.synchronize();encoding+=time.monotonic()-tick
  tick=time.monotonic();d01={};d10={};d11={};d00={};dfull={}
  for ref in refs:
   bw,bl,bfull=banks[ref];d01[ref]=core.match(qw,bl)[0]*keep;d10[ref]=core.match(ql,bw);d11[ref]=core.match(ql,bl)
   if args.smoke:d00[ref]=core.match(qw,bw)[0]*keep;dfull[ref]=core.match(ql,bfull)
  u01=np.empty((3,32,32),np.float32);u10=np.empty((3,4,32,32),np.float32);u11=np.empty_like(u10)
  for si,seed in enumerate(m['seeds']):
   chosen=v['seeds'][str(seed)][str(k)]['references'];u01[si]=np.minimum.reduce([d01[x] for x in chosen]);u10[si]=np.minimum.reduce([d10[x] for x in chosen]);u11[si]=np.minimum.reduce([d11[x] for x in chosen])
   if args.smoke:
    e0=float(np.abs(np.minimum.reduce([d00[x] for x in chosen])-z['W'][si,ki]).max());e1=float(np.abs(np.minimum.reduce([dfull[x] for x in chosen])-z['L'][si,ki]).max());concat=torch.cat([banks[x][1] for x in chosen]);direct=core.match(ql,concat);ec=float(np.abs(direct-u11[si]).max());del concat
    assert max(e0,e1,ec)<=2e-5,(cls,im,seed,e0,e1,ec);parity.append({'class':cls,'image':im,'seed':seed,'k':k,'original_whole_max_abs':e0,'original_lo_full_bank_max_abs':e1,'matched_crop_min_vs_concat_max_abs':ec})
  torch.cuda.synchronize();matching+=time.monotonic()-tick
  if not args.smoke:
   dest=cdir/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz');tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,image=np.array(im),u01=u01,u10=u10,u11=u11,original_grid_sha256=np.array(sha(p)));os.replace(tmp,dest)
  z.close()
  if i%20==0:print('FACTORIAL_PROGRESS',k,cls,i+1,len(ids),flush=True)
 counts.append({'class':cls,'images':len(ids),'unique_references':len(refs),'bank_build_seconds':st-bt,'query_encode_seconds':encoding,'matching_seconds':matching,'factorial_query_vectors_per_image_excluding_reused_common':len(refs)*(1024+4096+4096),'dot_products_per_image_excluding_reused_common':len(refs)*(1024+4096+4096)*8192,'original_w_common_reused':True})
 save(out/'progress.json',{'classes_completed':len(counts),'total_classes':15,'last_class':cls,'elapsed_s':time.monotonic()-t0});print('FACTORIAL_CLASS_COMPLETE',k,cls,flush=True)
 del banks;torch.cuda.empty_cache()
if args.smoke:
 assert len(parity)==15*2*3;save(out/'receipt.json',{'status':'PASS','scope':'15 classes × 2 normal calibration images × 3 seeds K4','tolerance':2e-5,'max_original_whole_abs':max(x['original_whole_max_abs'] for x in parity),'max_original_Lo_full_abs':max(x['original_lo_full_bank_max_abs'] for x in parity),'max_min_vs_concat_abs':max(x['matched_crop_min_vs_concat_max_abs'] for x in parity),'records':parity})
else:save(out/'complete.json',{'status':'SCORES_COMPLETE','k':args.k,'manifest_sha256':EXPECTED,'counts':counts,'elapsed_s':time.monotonic()-t0,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated()})
print('FACTORIAL_PRODUCER_COMPLETE',args.k,flush=True)
