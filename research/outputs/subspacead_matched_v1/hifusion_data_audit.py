import json,hashlib,pathlib,collections
root=pathlib.Path('data/visual_anomaly_(visa)_dataset'); manifest=json.load(open('manifest.json')); failures=[]; counts=collections.Counter()
for s in manifest['samples']:
 if s['role'] not in ('test',): continue
 p=root/s['image']; expected=s.get('image_audit',{}).get('sha256'); counts['test']+=1
 if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected: failures.append(str(p))
for cls,d in manifest['classes'].items():
 for seed in ('17','29','43'):
  for f in d['references'][seed]['4']:
   s=next(x for x in manifest['samples'] if x['image']==f); p=root/f; counts['references']+=1
   if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=s['image_audit']['sha256']: failures.append(str(p))
print(json.dumps({'counts':counts,'failures':failures},indent=2)); open('data_identity.json','w').write(json.dumps({'counts':counts,'failures':failures},indent=2))
