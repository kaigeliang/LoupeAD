"""Verify delta and reuse immutable prior crop assets without touching prior paths."""
import argparse,hashlib,json,os,tarfile,time
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main(root,old,expected):
 t=time.time();tar=root/'delta_package.tar';assert sha(tar)==expected
 with tarfile.open(tar) as f:
  for m in f.getmembers():
   assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts,m.name
   assert not (root/m.name).exists(),m.name
  f.extractall(root,filter='data')
 reuse=read(root/'reuse_inventory.json');linked=[]
 for name,info in reuse.items():
  src=old/'assets'/name;dest=root/'assets'/name
  assert src.stat().st_size==info['bytes'] and sha(src)==info['sha256'],str(src)
  assert not dest.exists();dest.parent.mkdir(parents=True,exist_ok=True);os.link(src,dest);linked.append(name)
 inv=read(root/'assets_inventory.json')
 for name,info in inv.items():
  p=root/'assets'/name;assert p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],name
 er=read(root/'evaluation_package_receipt.json')
 for name,info in er['inventory'].items():
  p=root/'evaluation'/name;assert p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],name
 receipt={'status':'ALL_ASSETS_AND_SEALED_EVALUATOR_VERIFIED','time_unix':time.time(),'delta_package_sha256':expected,'delta_package_bytes':tar.stat().st_size,'reused_prior_root':str(old),'reused_files':len(linked),'verified_asset_files':len(inv),'verified_asset_bytes':sum(v['bytes'] for v in inv.values()),'assets_inventory_sha256':sha(root/'assets_inventory.json'),'assets_manifest_sha256':sha(root/'assets/manifest.json'),'input_freeze_sha256':sha(root/'assets_input_freeze.json'),'evaluation_receipt_sha256':sha(root/'evaluation_package_receipt.json'),'evaluator_files_only_hashed_not_decoded':True,'prior_assets_changed':False,'gpu':False,'seconds':time.time()-t}
 (root/'transfer_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--sha256',required=True);a=p.parse_args();main(a.root,a.prior,a.sha256)
