from pathlib import Path
import csv,json,importlib.util
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R/'data';P=R/'plots';P.mkdir(exist_ok=True)
def move(a):
 h,w=a.shape[:2];dx,dy=round(12*w/448),round(-8*h/448)
 def ix(n,d):
  z=(np.arange(n)-d)%(2*(n-1));return np.minimum(z,2*(n-1)-z)
 return a[ix(h,dy)[:,None],ix(w,dx)[None,:]]
idx=json.loads((D/'selected_index.json').read_text());maps=np.load(D/'selected_rawmaps.npz');manifest=json.loads((D/'manifest.json').read_text());look={(r['image'],r['condition']):r for r in idx}
for im in sorted(set(r['image'] for r in idx)):
 cls=im.split('/')[0];rgb=np.array(Image.open(D/'rgb'/im).convert('RGB'));par=json.loads((R.parent/f'crop6_v1/groups/{cls}_s17/parameters.json').read_text());data=[]
 for co in ['clean','shift_12_m8']:
  r=look[im,co];raw=maps[r['key']];hf=.5*raw[0]/par['scales']['W']['iqr']+.5*raw[1]/par['scales']['H']['iqr'];data.append([np.array(Image.fromarray(rgb if co=='clean' else move(rgb)).resize((448,448))),*raw,hf])
 fig,ax=plt.subplots(2,5,figsize=(15,6.8));fig.suptitle(f'{cls} / {Path(im).name} | seed17 | {look[im,"clean"]["role"]}',fontsize=15)
 for col,name in enumerate(['Input','Whole W','High-detail crop H','Low-detail crop L','HiFusion']):
  vmax=None if col==0 else max(np.max(data[0][col]),np.max(data[1][col]))
  for row,co in enumerate(['clean','shift_12_m8']):
   a=ax[row,col];a.axis('off');a.set_title(name if row==0 else '',fontsize=11)
   if col==0:a.imshow(data[row][0])
   else:
    a.imshow(data[row][0]);a.imshow(data[row][col],cmap='inferno',vmin=0,vmax=vmax,alpha=.65)
    peak=np.unravel_index(np.argmax(data[row][col]),(448,448));a.plot(peak[1],peak[0],'+',color='cyan',markersize=10)
   if col==0:
    rr=look[im,co];a.text(0,-.05,f'{co}: score {rr["score"]:.2f}, threshold {rr["threshold"]:.2f}',transform=a.transAxes,fontsize=9)
   if col in [0,2]:
    for b in [192,256]:a.axvline(b,color='lime',alpha=.35,lw=.7);a.axhline(b,color='lime',alpha=.35,lw=.7)
 fig.text(.02,.02,'Existing sealed maps; shared clean/shift color limit within each arm. Cyan = maximum; green = crop boundaries. All images are normal.',fontsize=10)
 fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(P/f'{cls}_{Path(im).stem}.png',dpi=115);plt.close(fig)
rr=list(csv.DictReader((D/'hotspot_metrics.csv').open()));out=[]
for cls in ['capsules','chewinggum']:
 for subset in ['all_normal','persistent_new_fp']:
  for arm in ['W','H','L','HF']:
   for co in ['clean','shift_12_m8']:
    for reg in ['outer14','reflected_strip','seam14']:
     rows=[r for r in rr if r['class_name']==cls and r['arm']==arm and r['condition']==co and r['region']==reg and (subset=='all_normal' or r['persistent_new_fp']=='True')]
     out.append(dict(class_name=cls,subset=subset,arm=arm,condition=co,region=reg,n=len(rows),peak_fraction=np.mean([r['peak_in_region']=='True' for r in rows]),mass_fraction=np.mean([float(r['mass_fraction']) for r in rows]),area_fraction=float(rows[0]['area_fraction'])))
with (R/'hotspot_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for r in out:
 if r['arm']=='HF' and r['subset']=='persistent_new_fp':print(r)
