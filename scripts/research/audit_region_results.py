"""Independently reconstruct sealed region qualification counts and gates.

Does not import the predictor/evaluator/core. Rechecks table aggregation from
paired image records, error identities, component loss, percentile intervals,
and cross-host partial replay. This is a same-author consistency audit.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


def require(x,message):
    if not x:raise ValueError(message)


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())


def csvrows(p):
    with (gzip.open(p,'rt',newline='') if str(p).endswith('.gz') else open(p,newline='')) as f:return list(csv.DictReader(f))


def lines(p):
    with gzip.open(p,'rt') as f:return [json.loads(line) for line in f]


def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']


def close(a,b):require(abs(float(a)-float(b))<1e-11,'numeric consistency')


def run(result,prediction,partial,out):
    receipt=read(result/'receipt.json');pr=read(prediction/'receipt.json')
    require(receipt['prediction_receipt_sha256']==sha(prediction/'receipt.json'),'prediction receipt chain')
    for folder,r in ((result,receipt),(prediction,pr)):
        for name,h in r['artifacts'].items():require(sha(folder/name)==h,'sealed artifact '+name)
    pred={key(r):r for r in lines(prediction/'predictions.jsonl.gz')}
    paired=csvrows(result/'paired_images.csv.gz');require(len(paired)==len(pred)==11520,'matrix')
    arms=tuple(next(iter(pred.values()))['scores']);counters=collections.defaultdict(collections.Counter);expected_changes=set();lost=collections.Counter()
    for r in paired:
        k=key(r);d=json.loads(r['decisions']);q=pred[k]
        require(d==q['decisions'] and json.loads(r['scores'])==q['scores'],'paired/predicted identity')
        y=int(r['label']);sm=r['has_small']=='True';only=r['only_small']=='True';hits=int(r['small_local_hits'])
        for a,v in d.items():
            c=counters[k[:3]+(a,)];c[('TP' if v else 'FN') if y else ('FP' if v else 'TN')]+=1
            c['small_images']+=sm;c['small_image_TP']+=sm and v;c['only_small_images']+=only;c['only_small_TP']+=only and v;c['gated_small_hits']+=hits*v
            if v!=d['HF']:
                tr=('new_FP' if v else 'corrected_FP') if not y else ('corrected_FN' if v else 'new_FN')
                expected_changes.add(k+(a,tr))
                if not v:
                    lost[a,'small_FN']+=y and sm;lost[a,'small_hits']+=hits
    cells=csvrows(result/'cells.csv');require(len(cells)==len(counters)==720,'cell matrix')
    for c in cells:
        k=(c['class_name'],int(c['seed']),c['condition'],c['arm']);v=counters[k]
        for n in ('TP','FP','FN','TN','small_images','small_image_TP','only_small_images','only_small_TP','gated_small_hits'):require(int(c[n])==v[n],'cell '+n)
        close(c['fpr'],v['FP']/(v['FP']+v['TN']));close(c['recall'],v['TP']/(v['TP']+v['FN']))
    changed=csvrows(result/'error_changes.csv.gz')
    require(len(changed)==len(expected_changes) and {key(r)+(r['arm'],r['transition']) for r in changed}==expected_changes,'error identities')
    comp=csvrows(result/'small_component_changes.csv.gz')
    for a in arms:require(sum(r['arm']==a and r['change']=='lost' for r in comp)==lost[a,'small_hits'],'small component loss')
    summary=csvrows(result/'summary.csv')
    for s in summary:
        rr=[c for c in cells if c['arm']==s['arm'] and (s['scope']=='all' or c['condition']==s['scope'])]
        for n in ('fpr','recall','auroc','ap','small_pauc','small_recall','only_small_recall'):
            vv=[float(c[n]) for c in rr if c[n]!='']
            if vv:close(s['macro_'+n],sum(vv)/len(vv))
        for n in ('TP','FP','FN','TN','small_images','small_image_TP','small_components','gated_small_hits'):require(int(s[n])==sum(int(c[n]) for c in rr),'summary '+n)
    overall={r['arm']:r for r in summary if r['scope']=='all'};g=read(result/'gates.json')
    fd=float(overall['REGION']['macro_fpr'])-float(overall['HF']['macro_fpr']);rd=float(overall['REGION']['macro_recall'])-float(overall['HF']['macro_recall'])
    close(fd,g['REGION_minus_HF_macro_fpr']);close(rd,g['REGION_minus_HF_macro_recall'])
    require(g['new_small_FN']==lost['REGION','small_FN'] and g['lost_small_component_hits']==lost['REGION','small_hits'],'small gate counts')
    import numpy as np
    with np.load(result/'bootstrap_samples.npz',allow_pickle=False) as samples:
        for name,ci in g['intervals'].items():
            v=sorted(samples[name]);require(len(v)==2000 and all(math.isfinite(x) for x in v),'bootstrap samples')
            for p,n in ((.025,'lower'),(.975,'upper')):
                j=(len(v)-1)*p;i=int(j);close(ci[n],v[i]+(v[min(i+1,len(v)-1)]-v[i])*(j-i))
    subgroup=csvrows(result/'class_condition_protection.csv')
    bound=True
    for row in subgroup:
        dd={a:{n:sum(float(c[n]) for c in cells if c['arm']==a and c['class_name']==row['class_name'] and c['condition']==row['condition'])/3 for n in ('fpr','recall')} for a in ('HF','REGION')}
        f=dd['REGION']['fpr']-dd['HF']['fpr'];r=dd['REGION']['recall']-dd['HF']['recall'];close(f,row['fpr_delta']);close(r,row['recall_delta']);bound &= f<=.02+1e-12 and r>=-.02-1e-12
    op=(fd<=-.01 and g['intervals']['REGION_minus_HF_macro_fpr']['upper']<0 and rd>=-1e-12 and not lost['REGION','small_FN'] and not lost['REGION','small_hits'] and bound)
    m=g['mechanism'];mp=True
    for a in ('MULTITOP','SHUFFLED_REGION'):
        d=float(overall['REGION']['macro_small_pauc'])-float(overall[a]['macro_small_pauc']);close(d,m['beats_'+a]['delta']);mp &= d>=.01 and g['intervals']['REGION_minus_'+a+'_macro_small_pauc']['lower']>0
    for a in ('MAX','TOP2007','BOX7','BOX14','BOX28','BOX56'):mp &= float(overall['REGION']['macro_small_pauc'])-float(overall[a]['macro_small_pauc'])>1e-12
    require(bool(op)==g['operational_pass'] and bool(mp)==g['mechanism_pass'],'qualification gates')
    require(g['status']==('QUALIFIED_DEVELOPMENT_ONLY' if op and mp else 'NO_GO'),'qualification verdict')
    maximum=0.;old=lines(partial)
    for r in old:
        q=pred[key(r)];require(r['HF_payload_sha256']==q['HF_payload_sha256'] and r['decisions']==q['decisions'] and r['witness']==q['witness'],'cross-host partial replay')
        for a in arms:maximum=max(maximum,abs(r['scores'][a]-q['scores'][a]))
    require(maximum<1e-11,'cross-host score parity')
    require(not out.exists(),'new audit output')
    out.write_text(json.dumps(dict(status='PASS_SAME_AUTHOR_RESULT_CONSISTENCY_AUDIT',source_sha256=sha(__file__),result_receipt_sha256=sha(result/'receipt.json'),prediction_receipt_sha256=sha(prediction/'receipt.json'),cells_checked=720,paired_observations=11520,error_change_identities=len(changed),component_change_identities=len(comp),bootstrap_intervals=3,original_image_cluster_bootstrap_not_rerun=True,cross_host_replay_observations=len(old),cross_host_max_score_difference=maximum,operational_pass=bool(op),mechanism_pass=bool(mp),qualification=g['status'],independent_personnel_review=False),indent=2)+'\n')
    print(out.read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('result','prediction','partial','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.result,a.prediction,a.partial,a.output)
