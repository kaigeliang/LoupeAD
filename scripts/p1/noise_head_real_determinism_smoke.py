"""Two full exact training sequences per head on one class of normal-only features."""
import hashlib,json,os,time
from pathlib import Path
from common import ROOT,CONFIG,sha256,save_json
from run_rotref_minimal import load_frozen_model,verify_transferred_pins
if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise ValueError('ENVIRONMENT_MUST_PRECEDE_TORCH')
os.environ['XFORMERS_DISABLED']='1'
import cv2,numpy as np,torch,torch.nn as nn
from trace_core import normalize_features
from PIL import Image
planpath=ROOT/'research/outputs/noise_head_engineering_v2/protocol.json';plan=json.loads(planpath.read_text())
if (ROOT/'runs/noise_head_determinism_smoke_v2.json').exists():raise ValueError('SMOKE_RECEIPT_EXISTS')
if sha256(__file__)!=plan['smoke_sha256']:raise ValueError('SMOKE_HASH_MISMATCH')
for p,h in plan['input_sha256'].items():
 if sha256(ROOT/p)!=h:raise ValueError('INPUT_HASH_MISMATCH:'+p)
verify_transferred_pins()
config=json.loads(CONFIG.read_text());fit=json.loads((ROOT/plan['normal_fit_manifest']).read_text())['classes']['pcb1'];assert len(fit)==32
if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
model=load_frozen_model('cuda:0',config); arrays=[];start=time.monotonic()
for item in fit:
 p=ROOT/'data/visa_p1/raw'/item['image']
 if sha256(p)!=item['sha256']:raise ValueError('FIT_SHA_MISMATCH')
 with Image.open(p) as im:a=np.asarray(im.convert('RGB'))
 if hashlib.sha256('x'.join(map(str,a.shape)).encode()+b'|'+a.tobytes()).hexdigest()!=item['decoded_sha256']:raise ValueError('FIT_DECODE_MISMATCH')
 bgr=cv2.imread(str(p));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);tensor,grid=model.prepare_image(rgb);f=model.extract_features(tensor);np.random.seed(config['pca_random_state']);keep=model.compute_background_mask(f,grid,threshold=10,masking_type=True)
 if not np.any(keep):raise ValueError('EMPTY_MASK')
 arrays.append(normalize_features(f)[keep.ravel()])
fit_array=np.concatenate(arrays);mu=fit_array.mean(axis=0,dtype=np.float64).astype(np.float32);std=fit_array.std(axis=0,dtype=np.float64).astype(np.float32)
if not np.isfinite(std).all() or np.any(std<=1e-4):raise ValueError('FIT_SCALE_DEGENERATE')
fit_tensor=torch.from_numpy((fit_array-mu)/std).to('cuda:0')
class Head(nn.Module):
 def __init__(self,kind,dim):
  super().__init__();self.kind=kind
  if kind=='linear':self.net=nn.Linear(dim,1)
  else:
   self.hidden=nn.Linear(dim,128);self.out=nn.Linear(128,1)
   if kind=='random_hidden':self.hidden.requires_grad_(False)
   if kind=='adaptor_mlp':
    self.adaptor=nn.Linear(dim,dim);nn.init.zeros_(self.adaptor.weight);nn.init.zeros_(self.adaptor.bias)
 def forward(self,x):
  if self.kind=='linear':return self.net(x).squeeze(-1)
  if self.kind=='adaptor_mlp':x=x+0.1*self.adaptor(x)
  return self.out(torch.relu(self.hidden(x))).squeeze(-1)
def digest(head,opt):
 h=hashlib.sha256()
 for name,v in sorted(head.state_dict().items()):h.update(name.encode()+b'|'+v.detach().cpu().contiguous().numpy().tobytes())
 for idx,param in enumerate(head.parameters()):
  for name,v in sorted(opt.state.get(param,{}).items()):
   h.update(f'{idx}|{name}|'.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes() if torch.is_tensor(v) else repr(v).encode())
 return h.hexdigest()
results={};updates=0
for arm in ('linear','random_hidden','mlp','adaptor_mlp'):
 runs=[]
 for repetition in range(2):
  seed=17;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);head=Head(arm,fit_tensor.shape[1]).to('cuda:0');opt=torch.optim.Adam([x for x in head.parameters() if x.requires_grad],lr=plan['learning_rate'])
  generator=torch.Generator(device='cuda:0');generator.manual_seed(seed+10000);losses=[];head.train()
  for step in range(plan['steps_per_head']):
   if time.monotonic()-start>plan['smoke_wall_seconds_cap']:raise RuntimeError('SMOKE_BUDGET_REACHED')
   ids=torch.randint(len(fit_tensor),(plan['batch_size'],),device='cuda:0',generator=generator);normal=fit_tensor[ids]
   noise=torch.randn(normal.shape,device='cuda:0',generator=generator)*plan['noise_sigma'];negative=normal+noise
   logits=head(torch.cat((normal,negative),dim=0));target=torch.cat((torch.zeros(len(normal),device='cuda:0'),torch.ones(len(normal),device='cuda:0')))
   loss=nn.functional.binary_cross_entropy_with_logits(logits,target)
   if not torch.isfinite(loss):raise ValueError('NONFINITE_TRAINING')
   opt.zero_grad(set_to_none=True);loss.backward();opt.step();updates+=1
   if step in (0,plan['steps_per_head']-1):losses.append(float(loss.detach().cpu()))
  runs.append({'tensor_and_adam_sha256':digest(head,opt),'first_last_loss':losses});print(arm,repetition,updates,flush=True)
 if runs[0]!=runs[1]:raise ValueError('DETERMINISM_MISMATCH:'+arm)
 results[arm]=runs
out={'status':'PASS','protocol_sha256':sha256(planpath),'smoke_sha256':sha256(__file__),'environment':'CUBLAS_WORKSPACE_CONFIG=:4096:8 before torch import','normal_class':'pcb1','normal_images':32,'encoder_forwards':32,'optimizer_updates':updates,'fit_tokens':len(fit_tensor),'results':results,'elapsed_seconds':time.monotonic()-start,'scope':'Two 400-step runs per actual head on one normal-fit class. Matching model and Adam tensor digests tests repeatability on this hardware; does not measure anomaly performance or all classes/seeds.'}
save_json(ROOT/'runs/noise_head_determinism_smoke_v2.json',out);print(json.dumps(out,indent=2))
