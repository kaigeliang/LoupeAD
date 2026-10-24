"""Read-only helpers for the bounded post-mortem; never modify old experiments."""
from pathlib import Path
import json, hashlib, csv, subprocess
ROOT=Path(__file__).resolve().parents[2]
ENTRY=ROOT/'research/outputs/p3_crop_boundary_v1'
OUT=ENTRY/'diagnosis_v1'
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def verify_plan():
    p=read(OUT/'plan.json')
    for group in ('source_sha256','input_sha256'):
        for name,digest in p[group].items():assert sha(ROOT/name)==digest,name
    return p
def receipt(out,**kw):
    save(Path(out)/'receipt.json',dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),plan_sha256=sha(OUT/'plan.json'),artifacts={p.name:sha(p) for p in sorted(Path(out).iterdir()) if p.is_file() and p.name not in ('receipt.json','progress.json')},**kw))
