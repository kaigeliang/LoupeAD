from pathlib import Path
import json,csv
import numpy as np
from scipy.ndimage import binary_dilation,binary_erosion
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R/'data';idx=json.loads((D/'selected_index.json').read_text());maps=np.load(D/'selected_rawmaps.npz');out=[]
for r in idx:
 cls=r['class_name'];p=json.loads((R.parent/f'crop6_v1/groups/{cls}_s17/parameters.json').read_text());raw=maps[r['key']];h=(.5*raw[0]/p['scales']['W']['iqr']+.5*raw[1]/p['scales']['H']['iqr']).astype('float32');v=h.ravel().astype(float);k=len(v)//100
 ztop=(np.partition(v,len(v)-k)[-k:].mean()-p['arms']['HiFusion']['top']['median'])/p['arms']['HiFusion']['top']['iqr'];zmax=(v.max()-p['arms']['HiFusion']['max']['median'])/p['arms']['HiFusion']['max']['iqr'];assert abs(max(ztop,zmax)-r['score'])<1e-5
 proxy='NA';peak=np.unravel_index(np.argmax(h),h.shape)
 if cls=='chewinggum':
  a=np.array(Image.open(D/'rgb'/r['image']).convert('RGB'))
  if r['condition']!='clean':
   hh,ww=a.shape[:2];dx,dy=round(12*ww/448),round(-8*hh/448)
   def ix(n,d):
    z=(np.arange(n)-d)%(2*(n-1));return np.minimum(z,2*(n-1)-z)
   a=a[ix(hh,dy)[:,None],ix(ww,dx)[None,:]]
  gray=np.array(Image.fromarray(a).resize((448,448))).mean(-1);mask=gray>128;band=binary_dilation(mask,iterations=14)&~binary_erosion(mask,iterations=14);proxy=bool(band[peak])
 out.append(dict(**r,ztop=ztop,zmax=zmax,dominant='max' if zmax>=ztop else 'top',peak_x=int(peak[1]),peak_y=int(peak[0]),bright_object_boundary14_proxy=proxy))
with (R/'readout_components.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for cls in ['capsules','chewinggum']:
 rr=[r for r in out if r['class_name']==cls and r['role']=='persistent_new_fp' and r['condition']=='shift_12_m8'];print(cls,'max-dominated',sum(r['dominant']=='max' for r in rr),'/',len(rr),'object-boundary-proxy',sum(r['bright_object_boundary14_proxy']==True for r in rr))
# Contact sheet of every exported case: shifted HiFusion, same source scores; no new model.
ims=sorted(set(r['image'] for r in idx));fig,axes=plt.subplots(4,6,figsize=(15,10))
for ax,im in zip(axes.ravel(),ims):
 r=next(r for r in idx if r['image']==im and r['condition']=='shift_12_m8');raw=maps[r['key']];p=json.loads((R.parent/f'crop6_v1/groups/{r["class_name"]}_s17/parameters.json').read_text());hf=.5*raw[0]/p['scales']['W']['iqr']+.5*raw[1]/p['scales']['H']['iqr'];ax.imshow(hf,cmap='inferno');peak=np.unravel_index(np.argmax(hf),hf.shape);ax.plot(peak[1],peak[0],'+',color='cyan');ax.set_title(f'{r["class_name"]} {Path(im).stem}\n{r["role"]}',fontsize=8);ax.axis('off')
fig.suptitle('All 20 persistent new-FP images + 4 normal controls | shift | seed17\nPer-image color scaling here; use paired case figures for clean/shift magnitudes.',fontsize=12);fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(R/'plots/all_cases_contact.png',dpi=160);plt.close(fig)
rr=list(csv.DictReader((R/'registration_cells.csv').open()));templates=np.load(R/'templates.npz');fig,ax=plt.subplots(2,3,figsize=(12,8));failure=[]
for i,cls in enumerate(['capsules','chewinggum']):
 r=max([r for r in rr if r['class_name']==cls and r['seed']=='17'],key=lambda r:float(r['equivariance_error']));failure.append(r);a=np.array(Image.open(D/'rgb'/r['image']).convert('RGB'));hh,ww=a.shape[:2];dx,dy=round(int(r['dx'])*ww/448),round(int(r['dy'])*hh/448)
 def ix(n,d):
  z=(np.arange(n)-d)%(2*(n-1));return np.minimum(z,2*(n-1)-z)
 shifted=a[ix(hh,dy)[:,None],ix(ww,dx)[None,:]]
 ax[i,0].imshow(templates[f'{cls}_17'],cmap='gray');ax[i,0].set_title(cls+' normal reference template')
 ax[i,1].imshow(a);ax[i,1].set_title('normal-fit '+Path(r['image']).name)
 ax[i,2].imshow(shifted);ax[i,2].set_title(f'known shift ({r["dx"]},{r["dy"]})\nequivariance error {float(r["equivariance_error"]):.1f}px')
 for aa in ax[i]:aa.axis('off')
fig.tight_layout();fig.savefig(R/'plots/registration_failures.png',dpi=130);plt.close(fig);(R/'registration_failure_cases.json').write_text(json.dumps(failure,indent=2))
