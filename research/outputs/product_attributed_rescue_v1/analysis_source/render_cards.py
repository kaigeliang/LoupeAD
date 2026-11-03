import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
r=Path('/data/disk1/home/kgliang033/runs/product_attributed_rescue_l2_v1_20261103/results')
p=json.loads((r.parent/'source/protocol.json').read_text());parent=Path(p['source_run']);root=Path(p['data_root'])
pred=json.loads((r/'predictions.json').read_text());meta={(x['id'],x['seed']):x for x in json.loads((parent/'predictions/manifest.json').read_text())}
cohort=json.loads((parent/'cohort.json').read_text());ths={(x['class_name'],x['seed']):x for x in json.loads((r/'thresholds.json').read_text())}
changes=json.loads((r/'evaluation/changes.json').read_text())
selected={(x['id'],x['seed']) for x in changes if x['arm'] in ['raw_two_layer','product_gradient']}
for x in pred:
 if x['role']=='query' and '/Normal/' in x['id'] and x['official_score']>ths[x['class_name'],x['seed']]['official']:selected.add((x['id'],x['seed']))
 if x['role']=='query' and ((x['id'].endswith('/Normal/303.JPG') and x['seed']==1) or (x['id'].endswith('/Anomaly/059.JPG') and x['seed'] in [0,2])):selected.add((x['id'],x['seed']))
rows=[];out=r/'evaluation/cards';out.mkdir()
for x in pred:
 if (x['id'],x['seed']) not in selected:continue
 m=meta[x['id'],x['seed']];tau=ths[x['class_name'],x['seed']]
 f=root/x['id'];assert hashlib.sha256(f.read_bytes()).hexdigest()==cohort['identities'][x['id']]['sha256']
 im=Image.open(f).convert('RGB');w,h=im.size;sz=(int(w*448/h),448) if w>=h else (448,int(h*448/w))
 rgb=np.array(im.resize(sz,Image.Resampling.BICUBIC));H,W=rgb.shape[:2];rgb=rgb[:H-H%14,:W-W%14];H,W=rgb.shape[:2]
 gt=None
 if m['label']:
  f=root/m['mask'];assert hashlib.sha256(f.read_bytes()).hexdigest()==m['mask_sha256']
  gt=np.array(Image.open(f).convert('L').resize(sz,Image.Resampling.NEAREST))[:H,:W]>0
 with np.load(r/x['file']) as z:maps=z['maps'];mask=z['mask'];ix=z['indices']
 with np.load(r/x['gradient_file']) as z:mass=z['mass']
 fig,ax=plt.subplots(1,4,figsize=(16,4))
 for a in ax:
  a.imshow(rgb);a.axis('off')
  if gt is not None and gt.any():a.contour(gt,levels=[.5],colors='lime',linewidths=.8)
 ax[0].set_title('RGB + GT green')
 ax[1].imshow(np.ma.masked_where(~mask,mask),cmap='autumn',alpha=.4,vmin=0,vmax=1)
 ax[1].set_title(f'Estimated product F={mask.mean():.3f}\nalpha={x["alpha"][0]:.3f}, {x["alpha"][1]:.3f}')
 for a,j,arm in [(ax[2],0,'raw_two_layer'),(ax[3],4,'product_gradient')]:
  a.imshow(maps[j],extent=(0,W,H,0),cmap='magma',alpha=.5,vmin=0,vmax=max(float(maps[j].max()),1e-12))
  for y,c in zip(*np.nonzero(maps[j]>tau['rescue'][arm])):
   a.add_patch(Rectangle((c*14,y*14),14,14,fill=False,edgecolor='cyan',linewidth=1))
  a.set_title(f'{arm}\n{maps[j].max():.5f} / {tau["rescue"][arm]:.5f}')
 fig.suptitle(f'{x["id"]} | seed{x["seed"]} | label{m["label"]} | official{ x["official_score"]>tau["official"]}')
 fig.tight_layout();name=hashlib.sha256((x['id']+'|'+str(x['seed'])).encode()).hexdigest()[:16]+'.jpg'
 fig.savefig(out/name,dpi=90);plt.close(fig)
 rows.append(dict(id=x['id'],seed=x['seed'],label=m['label'],file=name,sha256=hashlib.sha256((out/name).read_bytes()).hexdigest()))
(out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n');print(len(rows),'cards')
