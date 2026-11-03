"""Post-hoc CPU design diagnostics; never changes the frozen verdict or selects lambda.

Predeclared before this diagnostic run: (1) metric/class/source influence;
(2) fixed-lambda training and same/cross-operator screen prediction;
(3) leave-one-fit-source sensitivity (original class scale held for comparability);
(4) feature redundancy/effective df and editor-energy mismatch.
All same-operator and refit results are exploratory on already exposed development
sources. No new encoder, images, hyperparameter sweep, or replacement assessment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x):return float(np.mean(x))


def fit_predict(x,y,z):
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd<1e-12,1,sd)
    a=(x-mu)/sd;b=(z-mu)/sd
    beta=np.linalg.solve(a.T@a+.1*len(a)*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return b@beta+y.mean()


def run(repo,output,data_run):
    p=repo/'research/outputs/probe_transfer_v1';root=data_run
    paths=[p/'protocol.json',p/'freeze.json',root/'manifest.json',root/'results.json',root/'predictions.json',root/'image_losses.json']+sorted((root/'inference').glob('*.json'))
    before={str(x):sha(x) for x in paths}
    cfg=read(p/'protocol.json');old=read(root/'results.json');losses=read(root/'image_losses.json')
    assert cfg['ridge_lambda_mean_loss']==.1
    images=[read(root/'inference'/(hashlib.sha256(s['image'].encode()).hexdigest()[:20]+'.json')) for s in read(root/'manifest.json')['samples']]
    assert all(s['complete'] for s in images)
    out={'status':'POST_HOC_SETTINGS_DIAGNOSTIC','new_encoder_forwards':0,'new_hyperparameter_choices':0,'original_verdict_unchanged':old['status'],'metric':{},'models':[],'fit_sensitivity':{},'energies':{}}
    perclass={}
    for c in cfg['classes']:
        rr=[r for r in losses if r['class_name']==c];simple=mean([r['simple'] for r in rr]);probe=mean([r['probe'] for r in rr]);delta=simple-probe
        perclass[c]=dict(simple_mae=simple,probe_mae=probe,delta=delta,relative=delta/simple,wins=sum(r['simple']>r['probe'] for r in rr),sources=len(rr))
    out['metric']={'classes':perclass,'mean_class_relative_improvement':mean([v['relative'] for v in perclass.values()]),'source_wins':sum(r['simple']>r['probe'] for r in losses),'screen_sources':len(losses),'without_each_class_delta':{c:mean([v['delta'] for k,v in perclass.items() if k!=c]) for c in cfg['classes']},'cashew_share_simple_mae':perclass['cashew']['simple_mae']/sum(v['simple_mae'] for v in perclass.values()),'primary_ci_halfwidth':(old['contrasts']['primary']['ci95'][1]-old['contrasts']['primary']['ci95'][0])/2}
    def rows(c,role,family,exclude=None):
        scale=old['scales'][c];xx=[];pp=[];yy=[];ids=[]
        for s in images:
            if s['class_name']!=c or s['role']!=role or s['image']==exclude:continue
            for a in s['anchors']:
                for k in range(2):
                    j=4+2*family+k;q=a['measures'][j]
                    xx.append(a['controls']+[v['energy'] for v in a['measures'][:4]]+[cfg['challenges'][j-4][1],q['energy'],q['changed_fraction'],q['clipped_fraction']])
                    pp.append([v['delta']/scale for v in a['measures'][:4]])
                    yy.append(q['delta']/scale);ids.append(s['image'])
        return np.array(xx),np.array(pp),np.array(yy),ids
    for c in cfg['classes']:
        probes=np.array([m['energy'] for s in images if s['class_name']==c for a in s['anchors'] for m in a['measures'][:4]])
        challenges=np.array([m['energy'] for s in images if s['class_name']==c for a in s['anchors'] for m in a['measures'][4:]])
        out['energies'][c]={'probe_rms_median':float(np.median(probes)),'challenge_rms_median':float(np.median(challenges)),'ratio_of_medians':float(np.median(challenges)/np.median(probes))}
        for family in (0,1):
            x,pp,y,ids=rows(c,'fit',family)
            record={'class_name':c,'train_operator':['shift','flip'][family],'fit_sources':len(set(ids)),'rows':len(ids),'arms':{}}
            for arm,train in [('simple',x),('probe',np.column_stack([x,pp]))]:
                sd=train.std(0);a=(train-train.mean(0))/np.where(sd<1e-12,1,sd);sv=np.linalg.svd(a,compute_uv=False)
                aa={'columns':train.shape[1],'constant_columns':np.flatnonzero(sd<1e-12).tolist(),'rank':int(np.linalg.matrix_rank(a)),'ridge_effective_df_without_intercept':float(np.sum(sv*sv/(sv*sv+.1*len(y))))}
                aa['train_mae']=mean(np.abs(fit_predict(train,y,train)-y))
                for label,testfamily in [('same',family),('cross',1-family)]:
                    z,zp,yt,_=rows(c,'screen',testfamily);zt=z if arm=='simple' else np.column_stack([z,zp]);pred=fit_predict(train,y,zt)
                    aa[label+'_screen_mae']=mean(np.abs(pred-yt));aa[label+'_constant_mean_mae']=mean(np.abs(y.mean()-yt))
                record['arms'][arm]=aa
            expected=next(v for v in old['per_class_direction'] if v['class_name']==c and v['train_operator']==record['train_operator'])
            assert all(abs(record['arms'][a]['cross_screen_mae']-expected['mae'][a])<1e-10 for a in ('simple','probe'))
            out['models'].append(record)
        sensitivity=[]
        for item in [s for s in images if s['class_name']==c and s['role']=='fit']:
            ds=[]
            for family in (0,1):
                x,pp,y,_=rows(c,'fit',family,exclude=item['image']);z,zp,yt,_=rows(c,'screen',1-family)
                e0=mean(np.abs(fit_predict(x,y,z)-yt));e1=mean(np.abs(fit_predict(np.column_stack([x,pp]),y,np.column_stack([z,zp]))-yt));ds.append(e0-e1)
            d=mean(ds);full=old['contrasts']['primary']['delta'];delta_class=perclass[c]['delta']
            sensitivity.append({'excluded_fit_image':item['image'],'class_delta':d,'overall_delta_other_classes_unchanged':full+(d-delta_class)/4})
        out['fit_sensitivity'][c]=sensitivity
    out['aggregate']={}
    for mode in ('train','same_screen','cross_screen'):
        simple=mean([r['arms']['simple'][mode+'_mae'] for r in out['models']]);probe=mean([r['arms']['probe'][mode+'_mae'] for r in out['models']])
        out['aggregate'][mode]={'simple_mae':simple,'probe_mae':probe,'delta':simple-probe,'relative':(simple-probe)/simple}
    out['metadata']={'input_hashes':before,'input_hashes_unchanged':before=={str(x):sha(x) for x in paths},'script_sha256':sha(Path(__file__)),'review_checkout_commit':'a5c3389683a4776262f633865e0df7f80a667781','experiment_commit':'12669d220f09c9aa82191939ff7e97758a6ad2ab','limitations':['All follow-up comparisons are post hoc, not new confirmation or replacement evidence.','Leave-one-fit sensitivity keeps original class-IQR units; it is not a confidence interval or independent replication.','Same-operator prediction is a diagnostic of scope, not a substitute for frozen cross-operator primary.','No hyperparameter was varied or selected. Mean-loss lambda=.1 equals sum-loss alpha=6.4 for original 64 training rows.']}
    assert out['metadata']['input_hashes_unchanged']
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:out[k] for k in ('metric','aggregate','energies')},indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();run(a.repo,a.output,a.run)
