"""Explicit isolated execution context; original six-class modules stay untouched."""
from pathlib import Path
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[3]
ASSET_ROOT = ROOT
PROTOCOL = ROOT / 'research/course/visa12_baselines/protocol.json'
MANIFEST = ROOT / 'research/course/visa12_v1/manifest.json'
DATA = ROOT / 'data/visa12/raw'
RUN = ROOT / 'runs/course_p1p2_visa12_v1'
OUT = ROOT / 'research/outputs/course_p1p2_visa12_v1'
WEIGHTS = {
    'weights/dinov2_vits14_pretrain.pth':'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9',
    'weights/ViT-L-14-336px.pt':'3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02',
    'third_party/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth':'415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4',
}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def key(image):return hashlib.sha256(image.encode()).hexdigest()[:20]
def config_id(method,track='common448',k=None,seed=None):return f'{method}_{track}'+(f'_k{k}_s{seed}' if k is not None else '')
def configurations(p):
    return [config_id('template'),config_id('template_noalign'),config_id('ae'),config_id('ac'),config_id('ac','native_ac518')]+[config_id('ad',t,k,s) for t in ['common448','native_ad448'] for k in p['shots'] for s in p['seeds']]

def protocol():
    p,m=read(PROTOCOL),read(MANIFEST)
    if sha(MANIFEST)!=p['accepted_data_manifest_sha256']:raise RuntimeError('Reviewed manifest changed')
    if sha(ROOT/p['accepted_review'])!=p['accepted_review_sha256']:raise RuntimeError('Data review changed')
    if m['audit_status']!='VERIFIED':raise RuntimeError('Data audit not verified')
    classes=p['execution_classes']
    return p,{**m,'classes':{c:m['classes'][c] for c in classes},'samples':[s for s in m['samples'] if s['class_name'] in classes]}

def progress(stage,**kwargs):
    value={'stage':stage,'updated_unix':time.time(),**kwargs}
    save(RUN/f'{stage}_progress.json',value);print(json.dumps(value,ensure_ascii=False),flush=True)
def cpu_jobs(worker,jobs,workers=4):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,*args) for args in jobs]
        return [f.result() for f in futures]

@lru_cache(maxsize=1)
def identity():
    protocol()
    paths=['scripts/visa12/run_baselines.py','research/course/visa12_baselines/common.py','research/course/visa12_baselines/models.py','research/course/visa12_baselines/protocol.json','research/course/visa12_v1/manifest.json','research/course/visa12_v1/review_receipt.json','research/course/source_snapshots.json','scripts/p1/run_diagnostic.py','scripts/p1/common.py','research/diagnostics/adapters.py','research/course/p1_operating_mask_protocol.json']
    paths += [str(x.relative_to(ROOT)) for x in sorted((ROOT/'research/diagnostics').glob('*.py')) if str(x.relative_to(ROOT)) not in paths]
    hashes={path:sha(ROOT/path) for path in paths}
    for repo,pin in read(ROOT/'research/course/source_snapshots.json').items():
        actual={path:sha(ROOT/'third_party'/repo/path) for path in pin['files']}
        if actual!=pin['files']:raise RuntimeError('Official source identity changed: '+repo)
        hashes['official_source_tree/'+repo]=hashlib.sha256(json.dumps(actual,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    for path,expected in WEIGHTS.items():
        hashes[path]=sha(ROOT/path)
        if hashes[path]!=expected:raise RuntimeError(f'Weight identity mismatch: {path}')
    environment={}
    for package in ['torch','torchvision','numpy','Pillow','scipy','opencv-python','faiss-cpu']:
        try:environment[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:environment[package]='NOT_INSTALLED_AS_THIS_DISTRIBUTION'
    payload={'schema':'visa12-baseline-identity-v1','input_code_weight_sha256':hashes,'environment':environment}
    payload['identity_sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return payload

def assure_identity():
    value=identity();RUN.mkdir(parents=True,exist_ok=True)
    if RUN.is_symlink() or not RUN.resolve().is_relative_to(ROOT.resolve()):raise RuntimeError('Run must be isolated inside this clone')
    path=RUN/'run_identity.json'
    if path.exists():
        if read(path)!=value:raise RuntimeError('Run/cache identity mismatch; do not reuse incompatible artifacts')
    else:
        # Existing predictions without an identity are never silently adopted.
        if (RUN/'predictions').exists() or (RUN/'features').exists():raise RuntimeError('Unidentified cache exists')
        save(path,value)
    return value
