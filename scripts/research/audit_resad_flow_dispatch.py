import ast, hashlib, json, math, argparse
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
root=Path(__file__).resolve().parents[2]
p=root/'cache/resad_qualification/train.py'
s=p.read_text(); node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='train')
ns=dict(math=math,torch=torch,F=F,get_position_encoding=lambda d,h,w:torch.zeros(d,h,w),get_logp=lambda d,z,j:-(z*z).sum(1)+j,logp_wrapper=lambda x:x,get_normal_boundary=lambda *a,**k:0.)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),ns)
class Decoder(torch.nn.Module):
 def __init__(self):
  super().__init__();self.scale=torch.nn.Parameter(torch.tensor(1.));self.calls=0
 def forward(self,x,*args):
  self.calls+=1;return x*self.scale,torch.zeros(len(x))
class Boundary:
 def __init__(self):self.counts=[0]*3
 def update_boundary(self,x,l):self.counts[l]+=1
args=SimpleNamespace(feature_levels=3,pos_embed_dim=2,device='cpu',flow_arch='conditional_flow_model',pos_beta=.05)
torch.set_num_threads(2);torch.manual_seed(17)
rows=[]
for epoch in [0,10]:
 ds=torch.nn.ModuleList([Decoder() for _ in range(3)]);opt=torch.optim.SGD(ds.parameters(),lr=.001);b=Boundary()
 feats=[torch.ones(32,2,h,h) for h in [56,28,14]]
 loss,n=ns['train'](args,feats,ds,opt,torch.zeros(32,1,224,224),b,epoch,N_batch=8192,FIRST_STAGE_EPOCH=10)
 rows.append(dict(epoch=epoch,decoder_calls=[d.calls for d in ds],boundary_updates=b.counts,parameter_changed=[d.scale.item()!=1 for d in ds],optimizer_steps=n))
 assert rows[-1]['decoder_calls']==[12,3,0]
 assert rows[-1]['parameter_changed']==[True,True,False]
r=dict(harness_initial_failure='Missing math import in probe namespace; corrected before successful run, no upstream changes',status='VERIFIED_SYNTHETIC_DISPATCH_ONLY',upstream_commit='0afc30e97cd340d80bd11ee9bcfdb6da50014d8d',train_file_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),method='AST extraction of unmodified train function; dummy differentiable decoders and loss/boundary helpers; normal masks; CPU',assumed_feature_sizes=[56,28,14],batch_size=32,N_batch=8192,channels=2,results=rows,limitations=['Feature sizes supplied, not measured from the actual timm backbone','No real flow, pretrained encoder, abnormal loss branch, detector training or accuracy evaluation','VQ and constraintor updates are outside this function and are not shown to be skipped','Does not establish impact on published results or research novelty'],training_budget_arithmetic=dict(epochs60_batches=10*(3629//32)+50*(5354//32),epochs100_batches=10*(3629//32)+90*(5354//32)))
(root/'research/outputs/crossworktree_direction_audit_v1/resad_flow_dispatch_audit.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
