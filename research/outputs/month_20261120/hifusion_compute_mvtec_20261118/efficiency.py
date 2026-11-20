"""Batch-1 fixed-calibration efficiency; official AD and five retrieval arms, no labels."""
import os,sys,time,json,hashlib,argparse
from pathlib import Path
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import numpy as np,cv2,torch,faiss
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms
from torch.nn import functional as F
import visa_large as v
root=v.OUT;adsrc=root/'official_ad/third_party/AnomalyDINO';sys.path.insert(0,str(adsrc));from src.backbones import DINOv2Wrapper
from src.utils import augment_image,dists2map
from src.post_eval import mean_top1p
parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--method',required=True,choices=['template','ad','whole','lo','hi','whole840','whole1008']);args=parser.parse_args();use_gpu=args.method!='template';m=json.loads(v.MF.read_text());assert v.sha(v.MF)==v.EXPECT
class LocalDINO(DINOv2Wrapper):
 def load_model(self):
  net=v.dinov2_vits14(pretrained=False);net.load_state_dict(torch.load(v.W,map_location='cpu',weights_only=True),strict=True);net.eval().requires_grad_(False)
  self.transform=transforms.Compose([transforms.Resize(self.smaller_edge_size,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))]);return net.to(self.device)
torch.set_num_threads(2);cv2.setNumThreads(1);faiss.omp_set_num_threads(2);torch.manual_seed(20261023);np.random.seed(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
model=LocalDINO('dinov2_vits14','cuda:0',smaller_edge_size=448) if use_gpu else None;net=model.model if use_gpu else None
def sync():
 if use_gpu:torch.cuda.synchronize()
resize=transforms.Resize(448,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True)
def tpl(im):
 with Image.open(v.DATA/im) as x:a=np.asarray(resize(x.convert('RGB'))).copy()
 h,w=a.shape[:2];return a[:h-h%14,:w-w%14]
def ad_load(im):
 bgr=cv2.imread(str(v.DATA/im),cv2.IMREAD_COLOR);assert bgr is not None;return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
def stats(a):
 return {'mean':float(np.mean(a)),'median':float(np.median(a)),'p95':float(np.quantile(a,.95))}
def makebank(refs,kind):
 if kind in ('whole840','whole1008'):return v.makebank(net,refs,int(kind[5:]),'whole')
 t=time.perf_counter()
 if kind=='template':
  refs_data={r:tpl(r) for r in refs};desc={r:cv2.resize(a,(56,56),interpolation=cv2.INTER_AREA).astype(np.float32)/255 for r,a in refs_data.items()};bank=(refs_data,desc)
 elif kind=='ad':
  feats=[]
  for r in refs:
   for aug in augment_image(ad_load(r)):
    x,_=model.prepare_image(aug);f=model.extract_features(x).astype(np.float32);faiss.normalize_L2(f);feats.append(f)
  bank=faiss.IndexFlatL2(384);bank.add(np.concatenate(feats))
 else:
  parts=[];part2=[]
  for r in refs:
   w,h,l,_=v.core.load_views(r);parts.append(v.core.encode(net,v.rotate([w],448)).reshape(-1,384))
   if kind in ('lo','hi'):part2.append(v.core.encode(net,v.rotate(l if kind=='lo' else h,448)).reshape(-1,384))
  bank=[torch.from_numpy(np.concatenate(parts)).cuda()]
  if part2:bank.append(torch.from_numpy(np.concatenate(part2)).cuda())
 sync();return bank,time.perf_counter()-t
def predict(im,kind,bank):
 sync();t0=time.perf_counter()
 if kind=='template':
  q=tpl(im);t1=time.perf_counter();qd=cv2.resize(q,(56,56),interpolation=cv2.INTER_AREA).astype(np.float32)/255;refs,desc=bank;best=min(refs,key=lambda r:float(np.mean((qd-desc[r])**2)));rr=refs[best];rr=rr if rr.shape==q.shape else cv2.resize(rr,(q.shape[1],q.shape[0]),interpolation=cv2.INTER_LINEAR);raw=np.mean(np.abs(q.astype(np.float32)-rr.astype(np.float32)),axis=2)/255;t2=time.perf_counter();amap=gaussian_filter(cv2.resize(raw,(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32);score=v.core.top(amap);t3=time.perf_counter();return score,amap,{'decode':t1-t0,'encode_mask':0.,'retrieval':t2-t1,'projection_readout':t3-t2,'total':t3-t0}
 if kind=='ad':
  image=ad_load(im);t1=time.perf_counter();x,grid=model.prepare_image(image);f=model.extract_features(x).astype(np.float32);np.random.seed(0);keep=model.compute_background_mask(f,grid,threshold=10,masking_type=True);faiss.normalize_L2(f);sync();t2=time.perf_counter();d=bank.search(f,1)[0].reshape(grid)/2.;d=np.where(keep.reshape(grid),d,0).astype(np.float32);t3=time.perf_counter();score=float(mean_top1p(d.flatten()));amap=cv2.resize(dists2map(d,image.shape),(448,448),interpolation=cv2.INTER_LINEAR);t4=time.perf_counter();return score,amap,{'decode':t1-t0,'encode_mask':t2-t1,'retrieval':t3-t2,'projection_readout':t4-t3,'total':t4-t0}
 if kind in ('whole840','whole1008'):
  side=int(kind[5:]);w=v.resized(im,448);big=v.resized(im,side);t1=time.perf_counter();raw=v.encode(net,[w],True);keep=v.geometry.foreground_mask(raw[0],v.BACK);q=v.encode(net,[big]);sync();t2=time.perf_counter();n=side//14;mask=cv2.resize(keep.astype(np.uint8),(n,n),interpolation=cv2.INTER_NEAREST).astype(bool);d=v.match(q,bank[0],(n,n))*mask;sync();t3=time.perf_counter();amap=v.core.render_whole(d);score=v.core.top(amap);t4=time.perf_counter();return score,amap,{'decode':t1-t0,'encode_mask':t2-t1,'retrieval':t3-t2,'projection_readout':t4-t3,'total':t4-t0}
 w,h,l,wh=v.core.load_views(im);t1=time.perf_counter();raw=v.encode(net,[w],True);keep=v.geometry.foreground_mask(raw[0],v.BACK);qw=F.normalize(torch.from_numpy(raw),dim=-1).numpy();ql=v.core.encode(net,l if kind=='lo' else h) if kind in ('lo','hi') else None;sync();t2=time.perf_counter();dw=v.match(qw,bank[0],(32,32))*keep;dl=v.match(ql,bank[1],(4,32,32)) if ql is not None else None;sync();t3=time.perf_counter();a=v.core.render_whole(dw);amap=a if dl is None else .5*a+.5*v.core.stitch(dl,wh,keep);score=v.core.top(amap);t4=time.perf_counter();return score,amap,{'decode':t1-t0,'encode_mask':t2-t1,'retrieval':t3-t2,'projection_readout':t4-t3,'total':t4-t0}
records=[];before=v.snap();start=time.monotonic()
for cls,cell in m['classes'].items():
 if args.smoke and cls!='candle':continue
 refs=cell['seeds']['0']['4']['references'];ids=cell['seeds']['0']['4']['calibration'];ids=ids[:2] if args.smoke else ids
 for kind in (args.method,):
  print('EFFICIENCY_BEGIN',cls,kind,flush=True);
  if use_gpu:torch.cuda.reset_peak_memory_stats()
  bank,build=makebank(refs,kind)
  for im in ids[:2]:predict(im,kind,bank)
  score,mp,_=predict(ids[0],kind,bank)
  if kind=='template':expected=float(np.load(root/'parity/template_course_common'/cls/'scores.npy')[0,2])
  elif kind=='ad':expected=float(np.load(root/'parity/anomalydino_native'/cls/(v.key(ids[0])+'.npz'))['scores'][0,2])
  elif kind in ('whole840','whole1008'):
   z=np.load(root/'production'/cls/(v.key(ids[0])+'.npz'));expected=v.core.top(z['s0_r'+kind[5:]])
  else:
   z=np.load(root/'anchor'/cls/(v.key(ids[0])+'.npz'));w=v.core.render_whole(z['W'][0,2]);a=w if kind=='whole' else .5*w+.5*v.core.stitch(z['L' if kind=='lo' else 'H'][0,2],tuple(z['wh']),z['keep']);expected=v.core.top(a)
  err=abs(score-expected);assert err<2e-5,('PARITY',cls,kind,score,expected,err)
  if use_gpu:torch.cuda.reset_peak_memory_stats()
  times=[]
  for im in ids:
   _,mp,t=predict(im,kind,bank);assert np.isfinite(mp).all();times.append(t)
  rec={'class':cls,'method':kind,'refs':refs,'calibration_ids':ids,'build_s':build,'bank_tokens':([len(x) for x in bank] if kind in ('whole','lo','hi','whole840','whole1008') else (bank.ntotal if kind=='ad' else len(refs))),'parity_error':err,'times':times,'summary':{k:stats([x[k] for x in times]) for k in times[0]},'peak_allocated':torch.cuda.max_memory_allocated() if kind!='template' else 0,'peak_reserved':torch.cuda.max_memory_reserved() if kind!='template' else 0};records.append(rec);del bank
  if use_gpu:torch.cuda.empty_cache()
  print('EFFICIENCY_COMPLETE',cls,kind,flush=True)
result={'status':'NORMAL_SMOKE_PASS' if args.smoke else 'COMPLETE_SHARED_DEVICE','manifest_sha256':v.EXPECT,'source_sha256':v.sha(__file__),'gpu_before':before,'gpu_after':v.snap(),'timing':'2 warmups, each fresh decode through map and score, batch1, CUDA synchronized; TAI GPU3 and 2 CPU threads; shared system; preprocessing includes generation of whole, high and low views for each HiFusion query','records':records,'elapsed_seconds':time.monotonic()-start};v.save(root/('efficiency_'+args.method+('_smoke' if args.smoke else '')+'.json'),result)
