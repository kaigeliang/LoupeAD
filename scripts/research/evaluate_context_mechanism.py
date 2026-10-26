"""Describe fixed diagnostic points after score-hidden visual ratings are sealed."""
import argparse
import hashlib
import json
import collections
from pathlib import Path
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);a=ap.parse_args();P=a.root
def read(name):return json.loads((P/name).read_text())
def sha(name):return hashlib.sha256((P/name).read_bytes()).hexdigest()
m=read('result/matches.json');key=read('blind_key.json');annotations=read('visual_annotations.json');s=read('selection.json')
assert annotations['ratings_hidden_at_annotation'] is True
assert len(annotations['cases'])==16
ann={x['opaque_id']:x for x in annotations['cases']}
assert set(ann)=={x['opaque_id'] for x in key}
allowed={'adequate','questionable','wrong'}
rows=[]
for b in key:
    i=b['point_index'];p=m['points'][i];v=ann[b['opaque_id']]
    assert set(v['ratings'])=={'A','B','C','D'} and set(v['ratings'].values())<=allowed
    row={**p,'opaque_id':b['opaque_id'],'visual_note':v['note']}
    for arm in ['ContextNormal','CenterNormal']:
        ratings=[v['ratings'][letter] for letter,c in b['candidates'].items() if c['arm']==arm]
        r=m['results'][arm];C=r['C'][i];R=r['R'][i];t=s['thresholds'][arm]
        row[arm]=dict(C=C,R=R,donors=r['donors'][i],ratings=ratings,
                      both_visually_adequate=all(x=='adequate' for x in ratings),
                      original_point_support=R<=t['t_ctr'] and (arm=='CenterNormal' or C<=t['t_ctx']))
    rows.append(row)
rows.sort(key=lambda r:r['point_id'])

def auc(pos,neg):
    pos=np.asarray(pos);neg=np.asarray(neg)
    return float(((pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)).mean())
def metrics(rs):
    out={}
    for arm in ['ContextNormal','CenterNormal']:
        pos=[r[arm]['R'] for r in rs if r['label']];neg=[r[arm]['R'] for r in rs if not r['label']]
        out[arm]=dict(AUROC=auc(pos,neg) if pos and neg else None,
                      normal_points=len(neg),defect_points=len(pos),
                      normal_median_R=float(np.median(neg)) if neg else None,
                      defect_median_R=float(np.median(pos)) if pos else None,
                      original_support_normal=sum(r[arm]['original_point_support'] for r in rs if not r['label']),
                      original_support_defect=sum(r[arm]['original_point_support'] for r in rs if r['label']))
    return out

all_metrics=metrics(rows)
qualified=[r for r in rows if r['ContextNormal']['both_visually_adequate']]
qualified_counts={str(label):sum(r['label']==label for r in qualified) for label in [0,1]}
eligible=min(qualified_counts.values())>=4
conditional=metrics(qualified) if eligible else None
pairlist=[]
for pair in range(1,9):
    pos=next(r for r in rows if r['pair']==pair and r['label'])
    neg=next(r for r in rows if r['pair']==pair and not r['label'])
    pairlist.append(dict(pair=pair,defect=pos['point_id'],normal=neg['point_id'],
                         **{arm:dict(defect_R=pos[arm]['R'],normal_R=neg[arm]['R'],
                                     defect_larger=pos[arm]['R']>neg[arm]['R']) for arm in ['ContextNormal','CenterNormal']}))
rng=np.random.default_rng(20261025);deltas=[]
for _ in range(2000):
    idx=rng.integers(0,8,size=8)
    ar={arm:auc([pairlist[j][arm]['defect_R'] for j in idx],[pairlist[j][arm]['normal_R'] for j in idx]) for arm in ['ContextNormal','CenterNormal']}
    deltas.append(ar['ContextNormal']-ar['CenterNormal'])
out=dict(status='DESCRIPTIVE_DEVELOPMENT_DIAGNOSIS',visual_reviewer='Codex; not independent human ground truth',
         all_point_metrics=all_metrics,context_both_adequate_counts=qualified_counts,
         conditional_interpretation_eligible=eligible,conditional_context_adequate_metrics=conditional,
         paired_bootstrap_AUROC_delta_context_minus_center=dict(replicates=2000,seed=20261025,
             estimate=all_metrics['ContextNormal']['AUROC']-all_metrics['CenterNormal']['AUROC'],
             percentile95=np.quantile(deltas,[.025,.975]).tolist()),
         pairwise=pairlist,rows=rows,
         annotation_sha256=sha('visual_annotations.json'),blind_key_sha256=sha('blind_key.json'),
         matches_sha256=sha('result/matches.json'),
         interpretation='GT-picked local positions, eight image pairs, score-hidden model visual ratings, previously exposed cohort. No detection or generalization claim; no threshold fitting.')
out['correspondence_rating_counts']={arm:dict(collections.Counter(x for r in rows for x in r[arm]['ratings'])) for arm in ['ContextNormal','CenterNormal']}
out['GT_context_applicability']=dict(defect_points=8,clean_ring_points=sum(r['ring_GT_fraction']==0 for r in rows if r['label']),
    contaminated_ring_points=sum(r['ring_GT_fraction']>0 for r in rows if r['label']),
    meaning='Pixel-mask overlap in nominal ring. Even zero pixel overlap does not make DINO ring features center-blind.')
out['decision']='NO_ADDED_VALUE_ESTABLISHED_FOR_CURRENT_CONTEXT_ROUTE'
out['causal_limit']='Only one clean-GT-ring defect point; pure normal-context/abnormal-center hypothesis remains underidentified. Coarse visual agreement is not ground-truth registration.'
(P/'evaluation.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['rows','pairwise']},indent=2,ensure_ascii=False))
