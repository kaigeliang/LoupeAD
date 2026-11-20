"""Verify a completely transferred offline decision-model snapshot, with SSH reconnection."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

import requests
from clef_transfer import BASE, HUB, LOCAL, REMOTE, REV, ROOT, digest


def main():
    url="https://huggingface.co/api/models/Cloudflare/clef-flash/revision/"+REV
    resp=requests.get(url,params={"blobs":"true"},timeout=30)
    resp.raise_for_status()
    listing=resp.json()
    assert listing["sha"]==REV
    files=[v for v in listing["siblings"] if "/" not in v["rfilename"]]
    expected={v["rfilename"]:(v["lfs"]["sha256"] if "lfs" in v else digest(LOCAL/v["rfilename"],v)) for v in files}
    assert len([n for n in expected if n.endswith(".safetensors")])==5
    record=dict(revision=REV,files=expected,bytes=sum(v["size"] for v in files))
    payload=json.dumps(record)
    code="""import hashlib,json,os,pathlib,sys
from pathlib import Path
record=json.loads(Path(sys.argv[1]).read_bytes())
base=Path(sys.argv[2]);hub=Path(sys.argv[3]);snap=Path(sys.argv[4])
for name,expected in record['files'].items():
    file=snap/name
    h=hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    assert h.hexdigest()==expected,(name,h.hexdigest(),expected)
ref=hub/'refs/main';ref.write_text(record['revision'])
temporary=base/'verified.json.partial'
temporary.write_text(json.dumps(record,indent=2)+'\\n')
os.replace(temporary,base/'verified.json')
print('OFFLINE_MODEL_VERIFIED',record['revision'],record['bytes'],flush=True)
"""
    receipt=BASE+"/verified.json"
    remote_expected=BASE+"/expected_release.json"
    command=" ".join(shlex.quote(v) for v in ("python3","-c",code,remote_expected,BASE,HUB,REMOTE))
    tmux="hcrop_snapshot_verify_1120"
    start="cat > "+shlex.quote(remote_expected)+ " && if ! test -s "+shlex.quote(receipt)+" && ! tmux has-session -t "+tmux+" 2>/dev/null; then tmux new-session -d -s "+tmux+" "+shlex.quote(command+" > "+BASE+"/verification.log 2>&1")+"; fi"
    host=os.environ.get("HICROP_TAI_HOST","TAI")
    socket=os.environ.get("HICROP_TAI_SOCKET","/private/tmp/hicrop-safe-1120.ctl")
    opts=["ssh","-o","ConnectTimeout=12","-o","ServerAliveInterval=15","-o","ControlMaster=auto",
          "-o","ControlPersist=300","-o","ControlPath="+socket,host]
    while subprocess.run([*opts,start],input=payload,text=True).returncode:
        time.sleep(8)
    while True:
        proc=subprocess.run([*opts,"cat "+shlex.quote(receipt)],capture_output=True,text=True)
        if proc.returncode==0:
            verified=json.loads(proc.stdout)
            assert verified==record
            (ROOT/"checks/clef_offline_snapshot.json").write_text(json.dumps(verified,indent=2)+"\n")
            print("REMOTE_SNAPSHOT_RECEIPT",len(expected),record["bytes"],flush=True)
            return
        time.sleep(12)


if __name__=="__main__":
    main()
