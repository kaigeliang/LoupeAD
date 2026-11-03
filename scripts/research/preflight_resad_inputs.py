"""Read-only source inventory and exact target mask-transform QA; no model execution."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
from PIL import Image
from torchvision import transforms as T
protocol,visa,mvtec,output=map(Path,sys.argv[1:]);assert not output.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=json.loads(protocol.read_text());start=time.monotonic();source=[]
for c in sorted(mvtec.iterdir()):
 if not (c/'train/good').is_dir():continue
 train=list((c/'train/good').glob('*.png'));test=list((c/'test').glob('*/*.png'));bad=[f for f in test if f.parent.name!='good'];missing=[str(f.relative_to(mvtec)) for f in bad if not (c/'ground_truth'/f.parent.name/(f.stem+'_mask.png')).is_file()]
 source.append(dict(category=c.name,train_normal=len(train),test_normal=len(test)-len(bad),source_anomaly=len(bad),missing_masks=missing))
resize=T.Resize(224,interpolation=T.InterpolationMode.NEAREST);crop=T.CenterCrop(224);rows=[]
for r in p['cases']:
 if not r['label']:continue
 f=visa/r['mask'];assert sha(f)==r['mask_sha256']
 raw=Image.open(f).convert('L');a=resize(raw);b=crop(a)
 counts=[int((np.asarray(x)>0).sum()) for x in [raw,a,b]]
 rows.append(dict(image=r['image'],category=r['category'],native_wh=list(raw.size),resized_wh=list(a.size),native_positive=counts[0],resized_positive=counts[1],cropped_positive=counts[2],removed_by_crop=counts[1]-counts[2],crop_retention=counts[2]/counts[1] if counts[1] else None))
 assert time.monotonic()-start<300
result=dict(status='SOURCE_INVENTORY_AND_MASK_GEOMETRY_QA_ONLY',protocol_sha256=sha(protocol),script_sha256=sha(__file__),source=source,source_scope='Directory counts and associated mask existence only; source RGB/mask content hashes and decodes not audited.',target_scope='All600 original target masks hash verified; torchvision Resize(int224,NEAREST),CenterCrop224 matches inspected mask transform. RGB semantic visibility and model outputs not evaluated.',rows=rows,summary=dict(n=len(rows),lost_at_resize=sum(x['resized_positive']==0 for x in rows),lost_at_crop=sum(x['resized_positive']>0 and x['cropped_positive']==0 for x in rows),partly_cropped=sum(0<x['cropped_positive']<x['resized_positive'] for x in rows)),seconds=time.monotonic()-start,encoder=0,gpu=0)
output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k in ['summary','seconds','source']}))
