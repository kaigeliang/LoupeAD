"""Independent CPU audit of frozen normal-only rotation pooling output."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
ARMS=['covariance','uniformmean','diagvariance','cyclicweights','uniformz']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def roc_ap(y,s):
    y=np.asarray(y,dtype=int); s=np.asarray(s); p=s[y==1]; n=s[y==0]
    auc=((p[:,None]>n).sum()+.5*(p[:,None]==n).sum())/(len(p)*len(n)); tp=0; seen=0; ap=0.
    for t in np.unique(s)[::-1]:
        z=s==t; add=int(y[z].sum()); tp+=add; seen+=int(z.sum()); ap+=add/len(p)*tp/seen
    return float(auc),float(ap)
def kkt(mat,u):
    u=np.asarray(u,dtype=float); g=mat@u; active=u>1e-10; obj=u@mat@u
    return max(abs(u.sum()-1), max(0.,-float(u.min())),float(np.max(abs(g[active]-obj))),max(0.,float(np.max(obj-g[~active]))) if (~active).any() else 0.)
def self_test():
    assert np.allclose(roc_ap([0,1,0,1],[0,1,1,2]),(.875,5/6)); d=np.diag([1.,2.,4.,8.]); u=1/np.diag(d); u/=sum(u); assert kkt(d,u)<1e-12; assert kkt(d,[1.,0,0,0])>0
    print('PASS independent KKT, manual AUROC/AP with ties')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run'); ap.add_argument('--protocol'); ap.add_argument('--output'); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    if not a.run or not a.protocol or not a.output: ap.error('requires --run --protocol --output')
    p=Path(a.run); protocol=read(a.protocol); seal=read(p/'score_seal.json'); receipt=read(p/'receipt.json')
    if sha(a.protocol)!=seal['protocol_sha256'] or receipt['protocol_sha256']!=seal['protocol_sha256']: raise ValueError('PROTOCOL_PIN')
    if seal['script_sha256']!=protocol['script_sha256'] or receipt['script_sha256']!=seal['script_sha256']: raise ValueError('SCRIPT_PIN')
    if sha(p/'score_seal.json')!=receipt['score_seal_sha256'] or set(seal['files'])!={'view_matrix.json','fit_parameters.json','scores.json'}: raise ValueError('SEAL_BINDING')
    for k,h in seal['files'].items():
        if sha(p/k)!=h: raise ValueError('SEAL_FILE '+k)
    for k,v in protocol['sources'].items():
        if sha(v['path'])!=v['sha256']: raise ValueError('SOURCE_PIN '+k)
    normal=read(protocol['sources']['normal_protocol']['path'])
    for k,v in normal['sources'].items():
        if sha(v['path'])!=v['sha256']: raise ValueError('NORMAL_SOURCE_PIN '+k)
    if receipt['source_hashes']!={k:v['sha256'] for k,v in protocol['sources'].items()} or receipt['normal_source_hashes']!={k:v['sha256'] for k,v in normal['sources'].items()}: raise ValueError('RECEIPT_SOURCE_PIN')
    if any(receipt[k]!=0 for k in ['model_forwards','training_updates','images_read','gt_masks_read']): raise ValueError('COST_MISMATCH')
    selection=read(normal['sources']['selection']['path']); role={}; labels={}
    for c,v in selection['classes'].items():
        ordered=sorted(v['calibration'],key=lambda x:hashlib.sha256(x.encode()).hexdigest())
        for name,items in [('fit',ordered[:16]),('cal',ordered[16:]),('query',v['queries']['normal']+v['queries']['anomaly'])]:
            for image in items: role[c,image]=name
        for label in ['normal','anomaly']:
            for image in v['queries'][label]: labels[c,image]=int(label=='anomaly')
    actual={(x['class'],x['image']):int(x['label']=='anomaly') for x in read(p/'evaluation_labels.json')}
    if actual!=labels or len(labels)!=96: raise ValueError('LABEL_IDENTITY')
    matrix=read(p/'view_matrix.json'); params=read(p/'fit_parameters.json'); scores=read(p/'scores.json'); metrics=read(p/'metrics.json'); transitions=read(p/'transitions.json')
    if (len(matrix),len(params),len(scores),len(metrics),len(transitions))!=(672,12,3360,60,384): raise ValueError('OUTPUT_COUNTS')
    source={}
    for r in read(protocol['sources']['view_scores']['path']):
        if r['gamma']==1.: source[r['class_name'],r['seed'],r['image'],r['role'],r['rotation_k']]=r['score']
    old={}
    for r in read(protocol['sources']['tta_scores']['path']):
        if r['arm']=='rotation' and r['k']==4: old[r['class_name'],r['seed'],r['image'],r['role']]=r['score']
    seen=set()
    for r in matrix:
        key=r['class'],r['seed'],r['image'],r['source_role'];
        if key in seen or role[r['class'],r['image']]!=r['role'] or [source[(*key,i)] for i in range(4)]!=r['views'] or old[key]!=r['old_tta'] or sum(r['views'])/4!=r['old_tta']: raise ValueError('VIEW_SOURCE_PARITY')
        seen.add(key)
    by={(x['class'],x['seed'],x['image'],x['arm']):x for x in scores}
    if len(by)!=3360 or {x['arm'] for x in scores}!=set(ARMS): raise ValueError('SCORE_KEYS')
    if len({(x['class'],x['seed'],x['arm']) for x in metrics})!=60 or len({(x['class'],x['seed']) for x in params})!=12: raise ValueError('METRIC_OR_PARAMETER_KEYS')
    maxerr=0.; maxkkt=0.
    for q in params:
        group=[r for r in matrix if r['class']==q['class'] and r['seed']==q['seed']]; fit=[r for r in group if r['role']=='fit']; cal=[r for r in group if r['role']=='cal']; assert (len(fit),len(cal),len(group))==(16,16,56)
        assert set(q['fit_paths'])=={r['image'] for r in fit} and set(q['cal_paths'])=={r['image'] for r in cal}
        x=np.array([r['views'] for r in fit]); centered=x-x.mean(axis=0); cov=centered.T@centered/15; ridge=max(float(np.trace(cov)/4)*1e-8,1e-12); shrink=(cov+np.diag(np.diag(cov)))*.5+np.eye(4)*ridge; diag=np.diag(np.diag(cov))+np.eye(4)*ridge
        med=np.median(x,axis=0); iqr=np.percentile(x,75,axis=0)-np.percentile(x,25,axis=0)
        for value,saved in [(cov,q['covariance']),(shrink,q['shrunken_covariance']),(diag,q['diagonal_covariance']),(med,q['view_median']),(iqr,q['view_iqr']),(ridge,q['ridge'])]: maxerr=max(maxerr,float(np.max(np.abs(np.asarray(value)-np.asarray(saved)))))
        if np.any(iqr<=0): raise ValueError('IQR_INVALID')
        u=np.asarray(q['u']); du=np.asarray(q['diag_u']); w=.125+.5*u; dw=.125+.5*du; optimal_diag=(1/np.diag(diag)); optimal_diag/=optimal_diag.sum()
        maxkkt=max(maxkkt,kkt(shrink,u),kkt(diag,du)); maxerr=max(maxerr,float(np.max(abs(du-optimal_diag))),float(np.max(abs(w-q['weights']))),float(np.max(abs(dw-q['diag_weights']))),float(np.max(abs(np.roll(w,1)-q['cyclic_weights']))))
        def vals(r):
            z=np.array(r['views']); return {'covariance':float(z@w),'uniformmean':sum(r['views'])/4,'diagvariance':float(z@dw),'cyclicweights':float(z@np.roll(w,1)),'uniformz':float(np.mean((z-med)/iqr))}
        for arm in ARMS:
            threshold=max(vals(r)[arm] for r in cal); maxerr=max(maxerr,abs(threshold-q['thresholds'][arm]));
            for name,subset in [('fit',fit),('cal',cal)]: maxerr=max(maxerr,abs(float(np.var([vals(r)[arm] for r in subset],ddof=1))-q['normal_variance'][name][arm]))
            for r in group:
                o=by[q['class'],q['seed'],r['image'],arm]; value=vals(r)[arm]; maxerr=max(maxerr,abs(o['score']-value),abs(o['threshold']-threshold));
                if o['predicted_anomaly']!=(value>threshold): raise ValueError('PREDICTION_MISMATCH')
    if maxerr>1e-8 or maxkkt>1e-9: raise ValueError('NUMERICAL_MISMATCH '+str((maxerr,maxkkt)))
    for m in metrics:
        c,seed,arm=m['class'],m['seed'],m['arm']; g=[r for r in matrix if r['class']==c and r['seed']==seed and r['role']=='query']; y=[labels[c,r['image']] for r in g]; values=[by[c,seed,r['image'],arm]['score'] for r in g]; pred=[by[c,seed,r['image'],arm]['predicted_anomaly'] for r in g]; auc,apv=roc_ap(y,values); fp=sum(z and not yy for z,yy in zip(pred,y)); fn=sum(not z and yy for z,yy in zip(pred,y));
        if max(abs(auc-m['auroc']),abs(apv-m['average_precision']),abs(fp-m['fp']),abs(fn-m['fn']))>1e-10: raise ValueError('METRIC_MISMATCH')
    tkeys=set()
    for t in transitions:
        c,seed,arm=t['class'],t['seed'],t['arm']; key=(c,seed,arm,t['label'],t['uniform_positive'],t['arm_positive']); assert key not in tkeys; tkeys.add(key); g=[r for r in matrix if r['class']==c and r['seed']==seed and r['role']=='query']; n=sum(labels[c,r['image']]==t['label'] and by[c,seed,r['image'],'uniformmean']['predicted_anomaly']==t['uniform_positive'] and by[c,seed,r['image'],arm]['predicted_anomaly']==t['arm_positive'] for r in g)
        if n!=t['count']: raise ValueError('TRANSITION_MISMATCH')
    ix={(m['class'],m['seed'],m['arm']):m for m in metrics}; classes=sorted({m['class'] for m in metrics}); seeds=sorted({m['seed'] for m in metrics})
    def agg(arm,seed=None):
        mm=[ix[c,s,arm] for c in classes for s in seeds if seed is None or s==seed]; return {'auroc':float(np.mean([x['auroc'] for x in mm])),'ap':float(np.mean([x['average_precision'] for x in mm])),'fp':float(np.mean([x['fp'] for x in mm])*len(classes)),'fn':float(np.mean([x['fn'] for x in mm])*len(classes))}
    ag={arm:agg(arm) for arm in ARMS}; b=ag['uniformmean']; v=ag['covariance']; controls=['diagvariance','cyclicweights','uniformz']; delta=v['auroc']-b['auroc']; fp=v['fp']-b['fp']; fn=v['fn']-b['fn']; reduction=b['fp']+b['fn']-v['fp']-v['fn']; sa=sum(agg('covariance',s)['auroc']>agg('uniformmean',s)['auroc'] for s in seeds); se=sum(sum(agg('covariance',s)[k] for k in ['fp','fn'])<sum(agg('uniformmean',s)[k] for k in ['fp','fn']) for s in seeds); rp=protocol['screen_decision']['ranking_path']; up=protocol['screen_decision']['utility_path']
    ranking={'auc_gain':delta>=rp['auroc_gain_vs_tta_min'],'ap_loss':b['ap']-v['ap']<=rp['ap_loss_vs_tta_max'],'best_control_auc_gain':v['auroc']-max(ag[k]['auroc'] for k in controls)>=rp['auroc_gain_vs_best_control_min'],'fp_increase':fp<=rp['fp_increase_per48_max'],'fn_increase':fn<=rp['fn_increase_per48_max'],'seed_auc':sa>=rp['reference_seeds_with_positive_auroc_gain_min']}; utility={'total_error_reduction':reduction>=up['total_fp_fn_reduction_vs_tta_min'],'fp_increase':fp<=up['fp_increase_per48_max'],'fn_increase':fn<=up['fn_increase_per48_max'],'best_control_error':min(ag[k]['fp']+ag[k]['fn'] for k in controls)-v['fp']-v['fn']>=up['total_error_reduction_vs_best_control_min'],'auc_loss':-delta<=up['auroc_loss_vs_tta_max'],'seed_error':se>=up['reference_seeds_with_lower_total_error_min']}
    out={'status':'PASS','rows':len(matrix),'scores':len(scores),'metrics':len(metrics),'transitions':len(transitions),'max_numeric_error':maxerr,'max_kkt_error':maxkkt,'aggregates':ag,'ranking_path':ranking,'utility_path':utility,'screen_supported':all(ranking.values()) or all(utility.values()),'seed_positive_auc':sa,'seed_error_improvement':se,'limitations':'Saved view scores only; no independent encoder, image, reference retrieval or sample acquisition audit. Source hashes validate pinned bytes, not scientific independence.'}
    Path(a.output).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out))
if __name__=='__main__': main()
