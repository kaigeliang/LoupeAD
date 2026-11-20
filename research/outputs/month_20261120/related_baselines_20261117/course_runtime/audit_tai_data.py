import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
mf=root/'course_runtime/course_manifest.json';full=root/'course_runtime/full_manifest.json';expect='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert sha(mf)==expect and sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';m=json.loads(mf.read_text());rows={r['image']:r for r in json.loads(full.read_text())['samples']};images=set()
for c,v in m['classes'].items():
 images.update(v['test'])
 for seed in m['seeds']:
  for k in m['shots']:
   cell=v['seeds'][str(seed)][str(k)];images.update(cell['references']);images.update(cell['calibration'])
for i,im in enumerate(sorted(images)):
 p=root/'data'/im;assert p.is_file() and sha(p)==rows[im]['image_audit']['sha256'],im
 if i%500==0:print('AUDIT_PROGRESS',i,len(images),flush=True)
out=root/'input_audit.json';assert not out.exists();out.write_text(json.dumps({'status':'PASS','manifest_sha256':expect,'full_manifest_sha256':sha(full),'verified_images':len(images)},indent=2)+'\n');print('INPUT_AUDIT_PASS',len(images),flush=True)
