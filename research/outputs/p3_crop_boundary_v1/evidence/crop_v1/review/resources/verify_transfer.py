"""Validate the isolated package transfer and every staged input; no inference."""
import hashlib,json,tarfile,time
from pathlib import Path
root=Path('/mnt/data/kaigeliang/p3_native_crop_v1_20261023')
p=root/'package.tar.partial'
expected='09158ee76a8d0b0009e003e2b5dda36d4676fcff11980a2af455edd8003f1ad0'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
assert p.stat().st_size==242309120
assert sha(p)==expected
with tarfile.open(p) as t:
 for m in t.getmembers():
  q=Path(m.name)
  assert m.isfile() and not q.is_absolute() and '..' not in q.parts
  assert not (root/q).exists()
 t.extractall(root)
p.rename(root/'package.tar')
inv=json.loads((root/'assets_inventory.json').read_text())
for rel,s in inv.items():
 f=root/'assets'/rel
 assert f.stat().st_size==s['bytes'] and sha(f)==s['sha256'],rel
erec=json.loads((root/'evaluation_package_receipt.json').read_text())
for rel,s in erec['inventory'].items():
 f=root/'evaluation'/rel
 assert f.stat().st_size==s['bytes'] and sha(f)==s['sha256'],rel
r={'status':'TRANSFER_AND_ALL_ASSETS_VERIFIED','unix':time.time(),'source':'kliang-server:/data/disk1/home/kgliang033/projects/aiaa3201/cache/local_only/p3_native_crop_v1_assets/package.tar','destination':str(root),'transport':'local authenticated SSH streamed relay','package_bytes':242309120,'package_sha256':expected,'assets_verified':len(inv),'evaluation_files_verified':len(erec['inventory']),'explicit_labels_or_GT_used_for_scoring':False,'GPU_compute':False,'existing_files_overwritten':False,'evaluation_seal':'evaluation directory must not be read by producer before score freeze'}
(root/'transfer_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r))
