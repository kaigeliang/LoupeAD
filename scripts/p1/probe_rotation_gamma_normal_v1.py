"""Fixed gamma operator qualification using normal pixels only and no GPU."""
import argparse,hashlib,json
from pathlib import Path
from common import ROOT,sha256,save_json
P=ROOT/'research/outputs/rotation_gamma_probe_v1/protocol.json';F=ROOT/'research/outputs/scan_readout_screen_v1/normal_fit_manifest.json'
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();plan=json.loads(P.read_text())
 if sha256(__file__)!=plan['runner_sha256'] or sha256(F)!=plan['normal_fit_sha256']:raise ValueError('PIN_MISMATCH')
 out=a.output.resolve()
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 import numpy as np,torch
 from PIL import Image
 from torchvision import transforms
 fit=json.loads(F.read_text());resize=transforms.Resize(448,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True);to_tensor=transforms.ToTensor();rows=[]
 for cls in plan['classes']:
  items=sorted(fit['classes'][cls],key=lambda x:hashlib.sha256(('rotation-bright-probe-v1|'+x['image']).encode()).digest())[:8]
  for item in items:
   path=ROOT/'data/visa_p1/raw'/item['image']
   if sha256(path)!=item['sha256']:raise ValueError('NORMAL_HASH_MISMATCH')
   with Image.open(path) as im:im=im.convert('RGB');t=to_tensor(resize(im));h,w=t.shape[-2:];t=t[:,:h-h%14,:w-w%14]
   for gamma in (.9,1.1):
    transformed=t.pow(gamma);newsat=float(((transformed>=1.0)&(t<1.0)).float().mean());ret=[]
    for sign in (-1,1):
     edit=t.clone();edit[:,112:120,112:120]=torch.clamp(edit[:,112:120,112:120]+sign*.1,0,1);d=(edit[:,112:120,112:120]-t[:,112:120,112:120]).abs().mean();post=(edit.pow(gamma)[:,112:120,112:120]-transformed[:,112:120,112:120]).abs().mean();ret.append(float(post/d) if float(d)>1/255 else None)
    rows.append({'class':cls,'image':item['image'],'gamma':gamma,'new_saturated_fraction':newsat,'edit_retention_minus_plus':ret})
 stats={};ok=True
 for cls in plan['classes']:
  stats[cls]={}
  for gamma in (.9,1.1):
   group=[r for r in rows if r['class']==cls and r['gamma']==gamma];sats=[r['new_saturated_fraction'] for r in group];rets=[[r['edit_retention_minus_plus'][d] for r in group if r['edit_retention_minus_plus'][d] is not None] for d in (0,1)];means=[float(np.mean(x)) if len(x)>=7 else None for x in rets];passed=max(sats)<=.01 and all(v is not None and v>=.85 for v in means);ok &= passed;stats[cls][str(gamma)]={'max_new_saturated_fraction':max(sats),'valid_counts':[len(x) for x in rets],'mean_retention_minus_plus':means,'pass':passed}
 out.mkdir(parents=True);save_json(out/'result.json',{'status':'GAMMA_PROBE_QUALIFIED' if ok else 'GAMMA_PROBE_NOT_QUALIFIED','gammas':[.9,1.,1.1],'classes':stats,'rows':rows,'protocol_sha256':sha256(P),'scope':'Normal-only pixel sanity. Gamma changes brightness and contrast and is not physical relighting; synthetic edits do not measure real defect retention.'});print(json.dumps({'status':'GAMMA_PROBE_QUALIFIED' if ok else 'GAMMA_PROBE_NOT_QUALIFIED','classes':stats},indent=2))
if __name__=='__main__':main()
