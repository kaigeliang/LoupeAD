from pathlib import Path
import concurrent.futures
import hashlib
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
ASSETS=[('dinov2_vits14_pretrain.pth','https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth',88283115,'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'),('ViT-L-14-336px.pt','https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt',934088680,'3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02')]
for name,url,size,expected in ASSETS:
    dest=ROOT/'weights'/name;dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        parts=ROOT/'cache/weight-parts'/name;parts.mkdir(parents=True,exist_ok=True);chunk=16*1024*1024
        spans=[(i,start,min(start+chunk,size)-1) for i,start in enumerate(range(0,size,chunk))]
        def fetch(s):
            i,start,end=s;p=parts/str(i)
            if not p.exists() or p.stat().st_size!=end-start+1:
                subprocess.run(['curl','-fLsS','--connect-timeout','20','--max-time','240','--retry','3','--range',f'{start}-{end}','-o',str(p),url],check=True)
                assert p.stat().st_size==end-start+1,(name,i,p.stat().st_size)
            return i
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for n,_ in enumerate(pool.map(fetch,spans),1):print(name,n,'/',len(spans),flush=True)
        with dest.with_suffix('.assembling').open('wb') as f:
            for i,_,_ in spans:f.write((parts/str(i)).read_bytes())
        dest.with_suffix('.assembling').replace(dest)
    assert dest.stat().st_size==size
    h=hashlib.sha256()
    with dest.open('rb') as f:
        while b:=f.read(4*1024*1024):h.update(b)
    assert h.hexdigest()==expected
    print('VERIFIED',name,expected,flush=True)
