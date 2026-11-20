"""Verify the pinned public decision model and stage its offline snapshot on TAI."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import requests

REV="22b75507981345858dd152fbd9a6f8c0c4068b0a"
BASE="/mnt/data/kaigeliang/hicrop_global_local_20261120/clef_runtime"
HUB=BASE+"/hf/hub/models--Cloudflare--clef-flash"
REMOTE=HUB+"/snapshots/"+REV
ROOT=Path(__file__).resolve().parent
LOCAL=Path("/private/tmp/hicrop-clef-model-1120")


def digest(path,blob):
    h=hashlib.sha256();git=hashlib.sha1()
    git.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block);git.update(block)
    if "lfs" in blob:
        assert h.hexdigest()==blob["lfs"]["sha256"]
    else:
        assert git.hexdigest()==blob["blobId"]
    return h.hexdigest()


def main():
    r=requests.get("https://huggingface.co/api/models/Cloudflare/clef-flash/revision/"+REV,params={"blobs":"true"},timeout=30)
    r.raise_for_status()
    listing=r.json()
    assert listing["sha"]==REV
    blobs={v["rfilename"]:v for v in listing["siblings"] if "/" not in v["rfilename"]}
    assert len([n for n in blobs if n.endswith(".safetensors")])==5
    assert {"joint_schema_model.py","config.json","processor_config.json","tokenizer.json","LICENSE"}<=blobs.keys()
    subprocess.run(["ssh","TAI","mkdir -p "+REMOTE+" "+HUB+"/refs"],check=True)
    written={}
    while len(written)<len(blobs):
        for n,b in blobs.items():
            p=LOCAL/n
            if n in written or not p.is_file() or p.stat().st_size!=b["size"]:continue
            sha=digest(p,b)
            try:
                subprocess.run(["rsync","-a","--partial",str(p),"TAI:"+REMOTE+"/"],check=True)
            except subprocess.CalledProcessError: continue
            written[n]=sha
            print("VERIFIED_AND_TRANSFERRED",n,b["size"],flush=True)
        if len(written)<len(blobs):time.sleep(20)
    with tempfile.TemporaryDirectory() as folder:
        checks=Path(folder)/"sha256.txt"
        checks.write_text("".join(h+"  "+n+"\n" for n,h in sorted(written.items())))
        rev=Path(folder)/"main"
        rev.write_text(REV)
        subprocess.run(["rsync","-a",str(checks),"TAI:"+BASE+"/"],check=True)
        subprocess.run(["ssh","TAI","cd "+REMOTE+" && sha256sum --quiet -c "+BASE+"/sha256.txt"],check=True)
        subprocess.run(["rsync","-a",str(rev),"TAI:"+HUB+"/refs/"],check=True)
    receipt=ROOT/"checks/clef_offline_snapshot.json"
    receipt.write_text(json.dumps(dict(revision=REV,files=written,bytes=sum(v["size"] for v in blobs.values())),indent=2)+"\n")
    subprocess.run(["rsync","-a",str(receipt),"TAI:"+BASE+"/verified.json"],check=True)
    print("CLEF_OFFLINE_VERIFIED",flush=True)


if __name__=="__main__":main()
