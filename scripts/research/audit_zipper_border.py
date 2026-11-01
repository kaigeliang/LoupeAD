"""Development diagnostic: fixed white-background border proxy, not defect GT.
Usage: CACHE OUTPUT. Resizes source to generated size using bilinear only.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
root,out=map(Path,sys.argv[1:]);assert not out.exists()
files={k:root/('zipper_'+k+'.png') for k in ['source','images','masks']}
g=Image.open(files['images']).convert('RGB');s=Image.open(files['source']).convert('RGB').resize(g.size,Image.Resampling.BILINEAR)
a=np.asarray(s);b=np.asarray(g);m=np.asarray(Image.open(files['masks']).convert('L'))>127
# Only white margins connected to left/right image boundary, for each row.
def margin(x):
 white=(x>240).all(2);left=np.logical_and.accumulate(white,axis=1);right=np.logical_and.accumulate(white[:,::-1],axis=1)[:,::-1]
 return left|right
n0=margin(a);n1=margin(b);changed=n0^n1;h,w=m.shape;central=np.zeros_like(m);central[h//4:3*h//4]=True
r={'status':'BORDER_PROXY_DIAGNOSIS_ONLY','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'inputs':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()},'size':[w,h],'mask_pixels':int(m.sum()),'changed_white_margin_pixels':int(changed.sum()),'mask_and_changed_margin':int((m&changed).sum()),'central_mask_pixels':int((m&central).sum()),'central_mask_and_changed_margin':int((m&changed&central).sum()),'limits':['Fixed RGB>240 boundary-connected white proxy, not semantic annotation.','Resize only, no registration or source inference.','Does not classify silhouette changes as benign or prove downstream label damage.','One previously viewed development case, not prevalence or method effectiveness.']}
out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
