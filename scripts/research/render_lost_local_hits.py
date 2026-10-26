"""CPU-only authenticated RGB/map atlas for fixed local-hit diagnostic cases."""
import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,importlib.util,json,resource,shutil,sys,tempfile,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import region_scan


def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')


def run(root,request,out):
 t=time.monotonic();r=read(request);assert not out.exists();assert sha(root/'score_receipt.json')==r['root_receipt_sha256'];assert sha(root/'protocol.json')==r['root_protocol_sha256']
 assert sha(root/'geometry.py')==r['geometry_sha256'];assert sha(Path(region_scan.__file__))==r['core_sha256']
 protocol=read(root/'protocol.json');parent=read(root/'score_receipt.json');pars={};arrays={};verified={};metadata=[]
 for g in sorted({x['group'] for x in r['targets']}):
  gp=root/'groups'/g;assert sha(gp/'score_receipt.json')==parent['groups'][g]['sha256'];gr=read(gp/'score_receipt.json')
  for n in ('rawmaps.npy','parameters.json','index.json'):
   h=sha(gp/n);assert h==gr['artifacts'][n];verified[str(gp/n)]=h
  pars[g]=read(gp/'parameters.json');arrays[g]=read(gp/'index.json')
 assert sha(root/'evaluation/masks.npz')==r['mask_sha256'];assert sha(root/'evaluation/index.json')==r['index_sha256'];ev=read(root/'evaluation/index.json')
 spec=importlib.util.spec_from_file_location('frozen_geometry',root/'geometry.py');geom=importlib.util.module_from_spec(spec);spec.loader.exec_module(geom)
 out.mkdir(parents=True);tiles=[]
 with tempfile.TemporaryDirectory(prefix='local-hit-gt-') as tmp:
  with zipfile.ZipFile(root/'evaluation/masks.npz') as z:
   assert z.namelist()==['masks.npy']
   with z.open('masks.npy') as src,open(Path(tmp)/'masks.npy','wb') as dst:shutil.copyfileobj(src,dst)
  masks=np.load(Path(tmp)/'masks.npy',mmap_mode='r')
  def payload(item):
   g=item['group'];row=arrays[g][item['raw_index']];assert row['image']==item['image'] and row['condition']==item['condition'] and row['seed']==item['seed']
   path=root/'assets/rgb'/item['image'];hh=sha(path);assert hh==protocol['input_files']['assets/rgb/'+item['image']];verified[str(path)]=hh
   raw=np.load(root/'groups'/g/'rawmaps.npy',mmap_mode='r');a=raw[item['raw_index']].copy();raw._mmap.close()
   hf,score=region_scan.hf_map_and_score(a,pars[g]);assert hashlib.sha256(hf.tobytes()).hexdigest()==item['HF_payload_sha256']
   rgb,*_=geom.load_views(root,item['image'],item['condition'])
   k=ev[item['GT_row']];assert (k['class_name'],k['condition'],k['image'])==(item['class_name'],item['condition'],item['image'])
   gt=masks[item['GT_row']].copy();assert int(gt.sum())==k['mask448_pixels']
   return rgb,hf,gt
  for item in r['targets']:
   assert time.monotonic()-t<900
   data=payload(item);normal=item.get('normal');n_data=payload(normal) if normal else None
   fig,ax=plt.subplots(2,3,figsize=(12,7.4));fig.subplots_adjust(left=.02,right=.94,bottom=.05,top=.88,wspace=.07,hspace=.25)
   vmax=max(float(data[1].max()/item['pixel_threshold']),float(n_data[1].max()/normal['pixel_threshold']) if normal else 1)
   crop_images=[]
   for ri,(it,d) in enumerate(((item,data),(normal,n_data))):
    if it is None:
     for a in ax[ri]:a.axis('off')
     ax[ri,1].text(.5,.5,'No normal FP with local support\nin this exact class / seed / condition',ha='center',va='center',transform=ax[ri,1].transAxes);continue
    rgb,hf,gt=d;x,y=it['peak_xy'];tau=it['pixel_threshold'];positive=hf>tau
    for a in ax[ri]:a.axis('off')
    ax[ri,0].imshow(rgb);ax[ri,0].contour(positive,levels=[.5],colors=['yellow'],linewidths=.65)
    if gt.any():ax[ri,0].contour(gt,levels=[.5],colors=['lime'],linewidths=.8)
    ax[ri,0].plot(x,y,'c+',markersize=8);ax[ri,0].set_title(('Lost defect' if ri==0 else 'Matched normal FP')+' / '+Path(it['image']).name)
    im=ax[ri,1].imshow(hf/tau,cmap='magma',vmin=0,vmax=vmax)
    if gt.any():ax[ri,1].contour(gt,levels=[.5],colors=['lime'],linewidths=.8)
    if ri==0:
     y0,x0,y1,x1=it['witness_box'];ax[ri,1].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='magenta',linewidth=1))
    ax[ri,1].set_title('HF / frozen pixel threshold')
    x0=max(0,min(352,x-48));y0=max(0,min(352,y-48));crop=rgb[y0:y0+96,x0:x0+96];ax[ri,2].imshow(crop)
    ax[ri,2].contour(positive[y0:y0+96,x0:x0+96],levels=[.5],colors=['yellow'],linewidths=.8)
    if gt.any() and gt[y0:y0+96,x0:x0+96].any():ax[ri,2].contour(gt[y0:y0+96,x0:x0+96],levels=[.5],colors=['lime'],linewidths=1)
    f=it['features'];ax[ri,2].set_title(f"96 px zoom; area={f['area']} peak/tau={f['peak_over_pixel_threshold']:.3f}\nW/H support={f['W_support_fraction']:.2f}/{f['H_support_fraction']:.2f}; ring={f['ring_contrast_ratio']:.2f}",fontsize=9)
    crop_images.append(crop.copy())
   fig.suptitle(f"Case {item['case']:02d}: {item['class_name']} / seed {item['seed']} / {item['condition']}\nGreen=GT, yellow=HF pixel mask, cyan=blind peak, magenta=REGION witness. Matched by peak severity only.",fontsize=11)
   cb=fig.add_axes([.95,.25,.012,.5]);fig.colorbar(im,cax=cb)
   name=f"case_{item['case']:02d}.png";fig.savefig(out/name,dpi=120);plt.close(fig)
   tiles.append((item,crop_images))
   metadata.append(dict(case=item['case'],target_image=item['image'],normal_image=normal['image'] if normal else None,file=name))
   rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert rss<2147483648
  # All target/native448 zooms, grouped five per sheet; no heatmap interpolation.
  for start in range(0,len(tiles),5):
   part=tiles[start:start+5];fig,ax=plt.subplots(len(part),2,figsize=(6,3*len(part)),squeeze=False)
   for j,(it,cc) in enumerate(part):
    for k in range(2):
     ax[j,k].axis('off')
     if k<len(cc):ax[j,k].imshow(cc[k],interpolation='nearest')
     else:ax[j,k].text(.5,.5,'No matched normal',ha='center',va='center')
     ax[j,k].set_title(f"{it['case']:02d} {it['class_name']} {it['condition']}\n"+('GT-hit HF hotspot' if k==0 else 'Normal FP hotspot'),fontsize=9)
   fig.tight_layout();fig.savefig(out/f'contact_{start//5+1:02d}.png',dpi=130);plt.close(fig)
  masks._mmap.close()
 assert not any(n in sys.modules for n in ('torch','cupy'))
 save(out/'receipt.json',dict(status='CPU_ATLAS_RENDERED',request_sha256=sha(request),source_sha256=sha(__file__),verified_inputs=verified,cases=metadata,seconds=time.monotonic()-t,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,encoder_calls=0,torch_imported=False,visual_review='PENDING',artifacts={p.name:sha(p) for p in out.iterdir()}))


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for n in ('root','request','output'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();run(a.root,a.request,a.output)
