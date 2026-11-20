"""Rebuild the frozen RGB and GT hash inventories from the local benchmark archive."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
root=HERE/"mvtec/rgb"
receipt=json.loads((HERE/"frozen_receipt.json").read_text())
manifest=json.loads((HERE/"manifest.json").read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
hashes={}
gt={}
for c,m in manifest["classes"].items():
    test=sorted((root/c/"test").glob("*/*.png"))
    assert m["test"]==[p.relative_to(root).as_posix() for p in test]
    for p in sorted((root/c/"train/good").glob("*.png"))+test:
        hashes[p.relative_to(root).as_posix()]=sha(p)
    for p in test:
        good=p.parent.name=="good"
        mask=None if good else root/c/"ground_truth"/p.parent.name/(p.stem+"_mask.png")
        gt[p.relative_to(root).as_posix()]={"label":0 if good else 1,"mask":None if good else mask.relative_to(root).as_posix(),"mask_sha256":None if good else sha(mask)}
for n,rows,indent,key in (("image_hashes.json",hashes,None,"hashes_sha256"),("ground_truth.json",gt,2,"ground_truth_sha256")):
    data=(json.dumps(rows,sort_keys=True,indent=indent)+"\n").encode()
    assert hashlib.sha256(data).hexdigest()==receipt[key],n
    (HERE/"mvtec"/n).write_bytes(data)
print("Verified",len(hashes),"RGB,",len(gt),"tests")
