"""Predeclared normal-only pixel clipping and artificial contrast check; CPU only."""
import argparse,hashlib,json
from pathlib import Path
from common import ROOT,sha256,save_json
P=ROOT/'research/outputs/rotation_brightness_probe_v1/protocol.json';F=ROOT/'research/outputs/scan_readout_screen_v1/normal_fit_manifest.json'

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();plan=json.loads(P.read_text())
 if sha256(__file__)!=plan['runner_sha256'] or sha256(F)!=plan['normal_fit_sha256']:raise ValueError('PIN_MISMATCH')
 out=a.output.resolve()
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 import numpy as np,torch
 from PIL import Image
 from torchvision import transforms
 fit=json.loads(F.read_text());resizer=transforms.Resize(448,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True);to_tensor=transforms.ToTensor();rows=[]
 for cls in plan['classes']:
  items=sorted(fit['classes'][cls],key=lambda x:hashlib.sha256(('rotation-bright-probe-v1|'+x['image']).encode()).digest())[:8]
  for item in items:
   path=ROOT/'data/visa_p1/raw'/item['image']
   if sha256(path)!=item['sha256']:raise ValueError('NORMAL_HASH_MISMATCH')
   with Image.open(path) as im:im=im.convert('RGB');t=to_tensor(resizer(im));h,w=t.shape[-2:];t=t[:,:h-h%14,:w-w%14]
   for magnitude in (.10,.05):
    for factor in (1-magnitude,1+magnitude):
     new_sat=float(((t*factor>1.0)&(t<1.0)).float().mean());ret=[]
     for direction in (-1,1):
      edit=t.clone();edit[:,112:120,112:120]=torch.clamp(edit[:,112:120,112:120]+direction*.1,0,1);d=(edit[:,112:120,112:120]-t[:,112:120,112:120]).abs().mean();post=(torch.clamp(edit*factor,0,1)[:,112:120,112:120]-torch.clamp(t*factor,0,1)[:,112:120,112:120]).abs().mean();ret.append(float(post/d) if float(d)>1/255 else None)
     rows.append({'class':cls,'image':item['image'],'magnitude':magnitude,'factor':round(factor,2),'new_saturated_fraction':new_sat,'edit_retention_minus_plus':ret,'grid_hw':[int(t.shape[-2]//14),int(t.shape[-1]//14)]})
 results={};chosen=None
 for magnitude in (.10,.05):
  ok=True;stats={}
  for cls in plan['classes']:
   stats[cls]={}
   for factor in (round(1-magnitude,2),round(1+magnitude,2)):
    group=[r for r in rows if r['class']==cls and r['magnitude']==magnitude and r['factor']==factor];sats=np.asarray([r['new_saturated_fraction'] for r in group]);rets=[[r['edit_retention_minus_plus'][d] for r in group if r['edit_retention_minus_plus'][d] is not None] for d in (0,1)];worst=float(np.max(sats));means=[float(np.mean(x)) if len(x)>=7 else None for x in rets];passed=worst<=.01 and all(v is not None and v>=.85 for v in means);ok &= passed;stats[cls][str(factor)]={'max_new_saturated_fraction':worst,'valid_counts':[len(x) for x in rets],'mean_retention_minus_plus':means,'pass':passed}
  results[str(magnitude)]={'all_pass':bool(ok),'classes':stats}
  if chosen is None and ok:chosen=magnitude
 out.mkdir(parents=True);save_json(out/'result.json',{'status':'PROBE_QUALIFIED' if chosen else 'NO_QUALIFYING_AMPLITUDE','selected_magnitude':chosen,'candidate_results':results,'rows':rows,'protocol_sha256':sha256(P),'scope':'Normal-only pixel-domain preflight. Synthetic edits, backgrounds and 32 images do not establish real defect preservation, realistic lighting or model performance. No model, no anomaly images or masks, no confirmation.'});print(json.dumps({'status':'PROBE_QUALIFIED' if chosen else 'NO_QUALIFYING_AMPLITUDE','selected_magnitude':chosen,'candidate_results':results},indent=2))
if __name__=='__main__':main()
