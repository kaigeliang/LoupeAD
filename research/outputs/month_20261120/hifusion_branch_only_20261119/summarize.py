import csv
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
cells=[read(p) for p in sorted((root/'cells').glob('*.json'))]
arms=('q0r0','q0r1','q1r0','q1r1')
summ=[]; shares=[]; errors=[]
for k in (1,2,4,8):
    block=[c for c in cells if c['k']==k]
    anchor=read(root.parent/'hifusion_query_reference_factorial_20261118'/f'k{k}_results.json')
    assert {c['category'] for c in block}==set(anchor['per_class_pixel_ap']) and len(block)==12
    boot=np.random.default_rng(20261118).integers(0,12,size=(10000,12))
    for c in block:
        assert (c['script'],c['protocol'])==(sha(root/'replay.py'),sha(root/'PROTOCOL.md'))
        source=root.parent/'hifusion_union_area_20261119'/'replay_receipts'/'union'/f"k{k}_{c['category']}.json"
        assert c['archive_sha256']==sha(source)
        assert {(r['seed'],r['arm']) for r in c['records']}=={(s,a) for s in range(3) for a in arms}
        errors.extend(abs(r['pixel_ap']-r['pixel_ap_131072']) for r in c['records'])
    for metric in ('pixel_ap','image_auroc'):
        data=np.array([[100*np.mean([r[metric] for r in c['records'] if r['arm']==a]) for a in arms] for c in block])
        whole=data[:,1]-data[:,0]; window=data[:,3]-data[:,2]
        for name,v in zip((*arms,'whole_effect','window_effect','interaction'),(*data.T,whole,window,window-whole)):
            lo,hi=np.quantile(v[boot].mean(axis=1),[.025,.975])
            summ.append(dict(k=k,metric=metric,contrast=name,mean=v.mean(),ci_low=lo,ci_high=hi,positive_classes=int((v>0).sum())))
    for view in ('whole','window'):
        for group in ('normal','defect','tiny'):
            rows=[r for c in block for r in c['sources'] if r['view']==view and r['group']==group]
            assert len(rows)==36
            count={f:sum(r[f] for r in rows) for f in ('total','same','ties')}
            shares.append(dict(k=k,view=view,group=group,**count,same_pct=100*count['same']/count['total']))
def save_csv(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
save_csv('paired_results.csv',summ)
save_csv('source_shares.csv',shares)
receipt=dict(cells=len(cells),metric_rows=sum(len(c['records']) for c in cells),max_ap_bin_difference=max(errors),count_over_0_001=sum(e>.001 for e in errors),protocol=sha(root/'PROTOCOL.md'),replay=sha(root/'replay.py'),new_encoder_forwards=0)
(root/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(receipt)
