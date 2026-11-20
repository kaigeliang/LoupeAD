"""Deliver completed reference-draw predictions from the second host with receipts arriving last."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent
CATEGORIES=("candle","capsules","pcb1","macaroni2","fryum","pcb4")
SECOND="kliang-server:projects/hicrop_global_local_20261120"
DEST="TAI:/mnt/data/kaigeliang/hicrop_global_local_20261120/public/branches/whole/"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=8 -o ConnectionAttempts=2"


def sync(*paths,filters=()):
    subprocess.run(["rsync","-a","-e",SSH,*filters,*map(str,paths)],check=True)


if __name__=="__main__":
    src=SECOND+"/public_branches/whole/"
    store=ROOT/"public/branches/whole"
    store.mkdir(parents=True,exist_ok=True)
    done=set()
    manifest=hashlib.sha256((ROOT/"public/manifest.json").read_bytes()).hexdigest()
    while len(done)<len(CATEGORIES):
        try:
            subprocess.run(["ssh","-o","ConnectTimeout=8","TAI","mkdir -p /mnt/data/kaigeliang/hicrop_global_local_20261120/public/branches/whole"],check=True)
            sync(src,str(store)+"/",filters=("--include=*.json","--exclude=*"))
            for c in CATEGORIES:
                index=store/f"{c}.json"
                if c in done or not index.exists(): continue
                record=json.loads(index.read_bytes())
                assert record["identity"]["manifest"]==manifest and record["category"]==c
                data=store/f"{c}.npz"
                sync(src+data.name,str(data))
                assert hashlib.sha256(data.read_bytes()).hexdigest()==record["scores"]
                sync(data,DEST)
                sync(index,DEST)
                done.add(c)
                print("DELIVERED",c,len(done),flush=True)
        except subprocess.CalledProcessError as err:
            print("CONNECTION_RETRY",err.returncode,flush=True)
        if len(done)<len(CATEGORIES): time.sleep(45)
    sync(SECOND+"/host_parity/verified.json",ROOT/"checks/public_secondary_parity.json")
