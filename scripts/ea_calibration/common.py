"""Frozen normal-budget intervention; keep historical scores and maps immutable."""
import csv, gzip, hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/course_p3_ea_calibration_v1'
AF = ROOT / 'research/outputs/course_p3_af_v1'
CM = ROOT / 'research/outputs/course_p3_crossmodel_v1'
SEEDS = (17,29,43)
CONDITIONS = ('clean','dim_070','bright_130','shift_12_m8')
def read(p): return json.loads(Path(p).read_text())
def gz(p):
    with gzip.open(p,'rt') as f: return json.load(f)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def key(s): return hashlib.sha256(s.encode()).hexdigest()[:20]
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def table(p,rr):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def check():
    p=read(OUT/'plan.json')
    for group in ('source_sha256','input_sha256'):
        for name,h in p[group].items(): assert sha(ROOT/name)==h,name
    return p
def rank_threshold(values,rank):
    a=np.asarray(values,dtype=np.float64)
    assert a.ndim==1 and np.isfinite(a).all() and 1<=rank<=len(a)
    return float(np.sort(a)[rank-1])
def transform(ac,ad,p):
    from research.course.p3_readout import scores
    from research.course.p3_crossmodel import align,fuse
    result={};aligned={}
    for name,row in [('AC',ac),('AD',ad)]:
        pars=p['experts'][name]
        base,_,_=scores(row['global_score'],row['local_max'],row['top1'],pars['fit'])
        result.update({name+'_'+a:float(base[a]) for a in ('B1','B2','B3','B4','P')})
        aligned[name]=align(base['P'],pars['alignment'])
    result.update({a:float(v) for a,v in fuse(aligned['AC'],aligned['AD']).items()})
    return result
