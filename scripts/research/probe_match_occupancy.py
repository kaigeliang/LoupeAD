"""Fixed normal-conditioned token occupancy diagnostic. PROTOCOL BASE MATCH FEATURES OUT."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
pp,bp,mp,fp,out=map(Path,sys.argv[1:]);assert not out.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads(pp.read_text());cases=json.loads(bp.read_text())['cases'];start=time.monotonic()
assert sha(mp/'receipt.json')==p['matching_receipt_sha256']
assert sha(fp/'receipt.json')==p['encoding_receipt_sha256']
assert sha(bp)==p['base_protocol_sha256']
mr={r['image']:r for r in json.loads((mp/'receipt.json').read_text())['records']}
fr={r['image']:r for r in json.loads((fp/'receipt.json').read_text())['records']}
cache={};rows=[];checks=0
for c in cases:
    a=mp/mr[c['image']]['file'];b=fp/fr[c['image']]['file']
    assert sha(a)==mr[c['image']]['sha256'] and sha(b)==fr[c['image']]['sha256'];checks+=2
    with np.load(a) as z:idx=z['index'].ravel().astype(int);dist=z['distance'].ravel()
    with np.load(b) as z:y=z['gt_fraction'].ravel()>0
    assert len(idx)==1024 and idx.min()>=0 and idx.max()<32768
    counts=np.bincount(idx,minlength=32768);assert counts.sum()==1024
    cache[c['image']]=(idx,dist,y,counts)
for cat in sorted({c['category'] for c in cases}):
    cc=[c for c in cases if c['category']==cat]
    for fold in range(5):
        train=[c for c in cc if not c['label'] and c['fold']!=fold]
        mu=np.mean([cache[c['image']][3] for c in train],axis=0)
        for c in cc:
            if c['fold']!=fold:continue
            idx,d,y,n=cache[c['image']]
            for arm,v in [('surprise',np.log((n[idx]+1)/(mu[idx]+1))),('occupancy',n[idx]),('distance',d)]:
                rows.append(dict(image=c['image'],category=cat,fold=fold,label=c['label'],persistent_miss=c['persistent_miss'],arm=arm,maximum=float(v.max()),ap=float(average_precision_score(y,v)) if y.any() else None))
for r in rows:
    ns=[n for n in rows if not n['label'] and (n['category'],n['fold'],n['arm'])==(r['category'],r['fold'],r['arm'])]
    r['normal_count']=len(ns);r['normal_at_or_above']=sum(n['maximum']>=r['maximum'] for n in ns)
summ=[]
for cat in sorted({c['category'] for c in cases}):
    for arm in ['surprise','occupancy','distance']:
        rs=[r for r in rows if r['category']==cat and r['arm']==arm and r['persistent_miss']]
        summ.append(dict(category=cat,arm=arm,n=len(rs),median_ap=float(np.median([r['ap'] for r in rs])),low_cost=sum(10*r['normal_at_or_above']<=r['normal_count'] for r in rs)))
lookup={(r['category'],r['arm']):r for r in summ};cats=sorted({c['category'] for c in cases})
wins=sum(lookup[c,'surprise']['median_ap']>=max(lookup[c,a]['median_ap'] for a in ['occupancy','distance'])+.05 for c in cats)
protect=all(lookup[c,'surprise']['median_ap']>=lookup[c,'distance']['median_ap']-.02 for c in cats)
gain=sum(lookup[c,'surprise']['low_cost']-lookup[c,'distance']['low_cost'] for c in cats)
result=dict(status='DIAGNOSTIC_FOLLOWUP_PASS' if wins>=3 and protect and gain>=10 else 'FIXED_OCCUPANCY_RECIPE_STOP',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),hash_checks=checks,elapsed=time.monotonic()-start,gate=dict(ap_wins=wins,protection=protect,low_cost_gain=gain),summaries=summ,rows=rows)
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
