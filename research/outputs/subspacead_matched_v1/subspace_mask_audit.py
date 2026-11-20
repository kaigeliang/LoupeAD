import json,pathlib,hashlib,numpy as np
from PIL import Image
m=json.load(open('manifest.json')); raw=pathlib.Path('data/visual_anomaly_(visa)_dataset'); prep=pathlib.Path('data/prepared/1cls'); errors=[]; n=0
for s in m['samples']:
 if s['role']!='test' or s['label']!=1: continue
 p=raw/s['mask']; q=prep/s['class_name']/'ground_truth/bad'/p.name; n+=1
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=s['mask_audit']['sha256'] or not q.is_file() or not np.array_equal(np.asarray(Image.open(p).convert('L'))>0,np.asarray(Image.open(q).convert('L'))>0):errors.append(str(p))
print(json.dumps({'count':n,'errors':errors},indent=2));open('mask_identity.json','w').write(json.dumps({'count':n,'errors':errors},indent=2))
