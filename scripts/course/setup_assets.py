"""Recreate pinned official sources/assets; never overwrite mismatched existing files."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
SOURCES={'AnomalyDINO':'https://github.com/dammsi/AnomalyDINO.git','dinov2':'https://github.com/facebookresearch/dinov2.git','AnomalyCLIP':'https://github.com/zqhang/AnomalyCLIP.git','spot-diff':'https://github.com/amazon-science/spot-diff.git'}
PROMPT='checkpoints/9_12_4_multiscale_visa/epoch_15.pth'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(4*1024*1024):h.update(b)
    return h.hexdigest()


def source(name,spec,verify_only):
    target=ROOT/'third_party'/name
    expected=dict(spec['files'])
    if name=='AnomalyCLIP':expected[PROMPT]='415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4'
    if target.exists():
        missing=[p for p in expected if not (target/p).is_file()]
        mismatched=[p for p,h in expected.items() if (target/p).is_file() and sha(target/p)!=h]
        if not missing and not mismatched:return len(expected)
        raise RuntimeError(f'Existing {name} snapshot differs; preserved without overwrite. Missing={missing[:5]}, mismatched={mismatched[:5]}')
    if verify_only:raise FileNotFoundError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['git','init',str(target)],check=True)
    subprocess.run(['git','-C',str(target),'remote','add','origin',SOURCES[name]],check=True)
    subprocess.run(['git','-C',str(target),'sparse-checkout','set','--no-cone','--stdin'],input='\n'.join('/'+p for p in expected)+'\n',text=True,check=True)
    subprocess.run(['git','-C',str(target),'fetch','--depth=1','--filter=blob:none','origin',spec['commit']],check=True)
    subprocess.run(['git','-C',str(target),'checkout','--detach','FETCH_HEAD'],check=True)
    for path,h in expected.items():assert sha(target/path)==h,(name,path)
    return len(expected)


def main(verify_only):
    sources=json.loads((ROOT/'research/course/source_snapshots.json').read_text());counts={name:source(name,spec,verify_only) for name,spec in sources.items()}
    weights={'weights/dinov2_vits14_pretrain.pth':'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9','weights/ViT-L-14-336px.pt':'3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'}
    if not verify_only and not all((ROOT/p).exists() for p in weights):subprocess.run([sys.executable,str(ROOT/'scripts/course/fetch_weights.py')],check=True)
    for path,h in weights.items():assert sha(ROOT/path)==h,path
    archive=ROOT/'data/downloads/VisA_20220922.tar'
    if not archive.exists() and not verify_only:subprocess.run([sys.executable,str(ROOT/'scripts/p1/download_visa_archive.py')],check=True)
    assert sha(archive)=='2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362'
    print(json.dumps(dict(status='PINNED_ASSETS_VERIFIED',source_files=counts,weights=weights,archive_bytes=archive.stat().st_size),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');args=p.parse_args();main(args.verify_only)
