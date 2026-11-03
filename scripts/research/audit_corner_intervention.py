"""Independent SVD readout and donor/gate audit of saved intervention vectors.

Usage: script RUN_DIR BASE_PROTOCOL PROTOCOL PRODUCER NEW_AUDIT
Does not independently rerun encoder or pixel edits.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='4'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

run,bp,pp,producer,out=map(Path,sys.argv[1:]);assert not out.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=json.loads((run/'result.json').read_text());b=json.loads(bp.read_text());p=json.loads(pp.read_text())
assert sha(pp)==r['protocol_sha256'] and sha(producer)==r['script_sha256']
assert sha(bp)==p['base_protocol_sha256']
assert sha(run/'head_and_donors.json')==r['head_and_donors_sha256']
assert sha(run/'global_features.npz')==r['vectors_sha256']
cases=b['cases'];rows=r['rows'];assert len(cases)==len(rows)==1202
with np.load(run/'global_features.npz') as z:original=z['original'];edited=z['edited']
assert original.shape==(1202,384) and edited.shape==(1202,2,384)
errors=[];donor_checks=0
for i,(c,v) in enumerate(zip(cases,rows)):
    assert all(c[k]==v[k] for k in ('image','category','label','fold'))
    for label,key in [(0,'normal_donor'),(1,'anomaly_donor')]:
        ds=[d for d in cases if d['category']==c['category'] and d['fold']!=c['fold'] and d['label']==label]
        expected=sorted(ds,key=lambda d:hashlib.sha256(('corner-donor17|'+c['image']+'|'+d['image']).encode()).digest())[0]['image']
        assert expected==v[key];donor_checks+=1
for cat in sorted({c['category'] for c in cases}):
    for fold in range(5):
        tr=[i for i,c in enumerate(cases) if c['category']==cat and c['fold']!=fold]
        te=[i for i,c in enumerate(cases) if c['category']==cat and c['fold']==fold]
        mean=original[tr].mean(0);scale=original[tr].std(0);scale[scale<1e-12]=1
        fit=Ridge(alpha=.01*len(tr),solver='svd').fit((original[tr]-mean)/scale,[cases[i]['label']*.5 for i in tr])
        for key,x in [('baseline',original),('normal_donor_score',edited[:,0]),('anomaly_donor_score',edited[:,1])]:
            predictions=fit.predict((x[te]-mean)/scale)
            errors.extend(abs(float(v)-rows[i][key]) for i,v in zip(te,predictions))
assert max(errors)<1e-7
eligible=[];summary_checks=0
for s in r['summaries']:
    vs=[v for v in rows if v['category']==s['category']]
    std=np.std([v['baseline'] for v in vs]);assert abs(std-s['baseline_std'])<1e-12
    effects=[]
    for g in s['groups']:
        group=[v for v in vs if v['label']==g['label']]
        effect=np.median([v['anomaly_donor_score']-v['normal_donor_score'] for v in group])/std
        assert abs(effect-g['median_label_effect_std'])<1e-12;effects.append(effect)
        summary_checks+=1
    for key,auc in s['aucs'].items():assert abs(roc_auc_score([v['label'] for v in vs],[v[key] for v in vs])-auc)<1e-12
    if all(e>=.05 for e in effects):eligible.append(s['category'])
assert eligible==r['eligible_categories']
assert (len(eligible)>=3)==(r['status']=='DIAGNOSTIC_RELIANCE_FOLLOWUP')
audit=dict(status='PASS',result_sha256=sha(run/'result.json'),audit_script_sha256=sha(__file__),models_refit=30,predictions_checked=len(errors),max_prediction_difference=max(errors),donor_checks=donor_checks,label_effect_summaries_checked=summary_checks,auc_checks=18,eligible_categories=eligible,limits=['Independent sklearn SVD fit and saved-vector evaluation, not independent encoder or pixel-edit replay.','No causal interpretation beyond this fixed corner-paste experiment.'])
out.write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit))
