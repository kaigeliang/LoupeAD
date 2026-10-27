"""Independent saved-output audit; never re-encodes images or queries labels for fitting."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

MAPS=['matched','querydrift','wronghalf','secondsource','phase0','rematchmean','fixedmean']
OFFSETS=[(0,0),(7,0),(0,7),(7,7)]
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(p.read_text())
def pool(x,mask):
    y=np.where(mask,x,0).astype(np.float64); n=int(len(y)*.01)
    return float(np.max(y) if n==0 else np.sort(y)[-n:].mean())
def interp(feature,grid,idx,offset):
    h,w=grid; yy,xx=divmod(int(idx),w); dx,dy=offset; x=xx+dx/14.; y=yy+dy/14.
    x0=int(np.floor(x)); y0=int(np.floor(y)); x1=min(x0+1,w-1); y1=min(y0+1,h-1); ax=x-x0; ay=y-y0
    f=feature.reshape(h,w,-1); z=(1-ay)*((1-ax)*f[y0,x0]+ax*f[y0,x1])+ay*((1-ax)*f[y1,x0]+ax*f[y1,x1]); return z/max(float(np.linalg.norm(z)),1e-12)
def roc_ap(y,s):
    y=np.array(y); s=np.array(s); pos=y==1; neg=~pos
    roc=float(((s[pos,None]>s[None,neg]).sum()+.5*(s[pos,None]==s[None,neg]).sum())/(pos.sum()*neg.sum()))
    vals=np.unique(s)[::-1]; tp=0; n=0; ap=0
    for val in vals:
        at=s==val; inc=int(np.sum(y[at])); tp+=inc; n+=int(at.sum()); ap+=inc/pos.sum()*tp/n
    return roc,float(ap)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run'); ap.add_argument('--output'); ap.add_argument('--protocol'); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test:
        assert np.allclose(roc_ap([0,1,0,1],[0,1,1,2]),(0.875, 5/6))
        f=np.arange(12,dtype=np.float64).reshape(12,1)+1
        assert np.isclose(interp(f,(3,4),0,(7,7))[0],1)
        assert pool(np.array([1.,2.,3.]),np.array([1,1,0],bool))==2
        print('PASS independent pooling, ties, AP, interpolation'); return
    if not a.run or not a.output or not a.protocol: ap.error('--run, --output and --protocol required')
    p=Path(a.run); protocol=read(Path(a.protocol)); seal=read(p/'score_seal.json'); receipt=read(p/'receipt.json')
    if sha(Path(a.protocol))!=seal['protocol_sha256'] or receipt['protocol_sha256']!=seal['protocol_sha256']: raise ValueError('PROTOCOL_MISMATCH')
    if set(seal['files'])!={'features_manifest.json','grids.npz','raw_aux.json','normalization.json','scores.json','bank_comparison.json'}: raise ValueError('SEAL_CONTENT_MISMATCH')
    if seal['script_sha256']!=receipt['script_sha256'] or seal['script_sha256']!=protocol['script_sha256']: raise ValueError('SCRIPT_PIN_MISMATCH')
    for k,v in protocol['sources'].items():
        if sha(Path(v['path']))!=v['sha256']: raise ValueError('SOURCE_PIN_MISMATCH '+k)
    normal=read(Path(protocol['sources']['normal_protocol']['path']))
    for k,v in normal['sources'].items():
        if sha(Path(v['path']))!=v['sha256']: raise ValueError('NORMAL_SOURCE_PIN_MISMATCH '+k)
    for name,digest in seal['files'].items():
        if sha(p/name)!=digest: raise ValueError('SEAL_MISMATCH '+name)
    if sha(p/'score_seal.json')!=receipt['score_seal_sha256']: raise ValueError('RECEIPT_SEAL_MISMATCH')
    manifest=read(p/'features_manifest.json'); paths={x['image']:x for x in manifest}
    for x in manifest:
        if sha(p/x['file'])!=x['sha256']: raise ValueError('FEATURE_HASH '+x['file'])
    raw=read(p/'raw_aux.json'); grids=np.load(p/'grids.npz'); rows=read(p/'scores.json'); norms=read(p/'normalization.json'); labels={(x['class'],x['image']):int(x['label']=='anomaly') for x in read(p/'evaluation_labels.json')}; saved=read(p/'metrics.json')
    max_pool=max(abs(pool(grids[r['id']+'_'+k],grids[r['id']+'_score_keep'])-r[k]) for r in raw for k in MAPS)
    if max_pool>2e-6: raise ValueError('POOL_MISMATCH '+str(max_pool))
    arms_expected={'tta_only','phase0','matched_only','tta_matched','tta_querydrift','tta_wronghalf','tta_secondsource','tta_rematchmean','tta_fixedmean','tta_phase0','rematchmean_only','fixedmean_only'}
    if len(raw)!=672 or len(rows)!=672*12 or len(saved)!=12*12 or {x['arm'] for x in rows}!=arms_expected: raise ValueError('COUNT_OR_ARM_MISMATCH')
    by={(x['class'],x['seed'],x['image'],x['arm']):x for x in rows};
    if len(by)!=len(rows): raise ValueError('DUPLICATE_SCORE_KEYS')
    max_score=0.; max_param=0.
    for n in norms:
        group=[r for r in raw if r['class']==n['class'] and r['seed']==n['seed']]; fit=[r for r in group if r['role']=='fit']; cal=[r for r in group if r['role']=='cal']; assert len(fit)==len(cal)==16
        scales={}
        for k,v in n['normalization'].items():
            x=np.array([r[k] for r in fit]); med=float(np.median(x)); spread=float(np.percentile(x,75)-np.percentile(x,25)); assert spread>0
            scales[k]=(med,spread); max_param=max(max_param,abs(med-v['median']),abs(spread-v['iqr']))
        def score(r,arm):
            def z(k): return (r[k]-scales[k][0])/scales[k][1]
            if arm=='tta_only': return z('tta')
            if arm=='phase0': return z('phase0')
            if arm.endswith('_only'): return z(arm[:-5])
            return max(z('tta'),z(arm[4:]))
        for arm,t in n['thresholds'].items():
            threshold=max(score(r,arm) for r in cal); max_param=max(max_param,abs(threshold-t))
            for r in group:
                s=by[(n['class'],n['seed'],r['image'],arm)]; max_score=max(max_score,abs(score(r,arm)-s['score']),abs(threshold-s['threshold']))
    if max(max_score,max_param)>1e-9: raise ValueError('NORMALIZATION_SCORE_MISMATCH')
    metrics=[]; max_metric=0
    for item in saved:
        c,seed,arm=item['class'],item['seed'],item['arm']; group=[r for r in raw if r['class']==c and r['seed']==seed and r['role']=='query']; y=[labels[c,r['image']] for r in group]; vals=[by[c,seed,r['image'],arm]['score'] for r in group]; decision=[by[c,seed,r['image'],arm]['score']>by[c,seed,r['image'],arm]['threshold'] for r in group]
        auc,apv=roc_ap(y,vals); fp=sum(z and not t for z,t in zip(decision,y)); fn=sum(not z and t for z,t in zip(decision,y)); max_metric=max(max_metric,abs(auc-item['auroc']),abs(apv-item['average_precision']),abs(fp-item['fp']),abs(fn-item['fn'])); metrics.append({**item,'auroc':auc,'average_precision':apv,'fp':fp,'fn':fn})
    if max_metric>1e-10: raise ValueError('METRIC_MISMATCH')
    transitions=read(p/'transitions.json'); assert len(transitions)==12*11*8
    transition_keys=set()
    for t in transitions:
        key=(t['class'],t['seed'],t['arm'],t['label'],t['tta_positive'],t['arm_positive']);
        if key in transition_keys: raise ValueError('DUPLICATE_TRANSITION')
        transition_keys.add(key)
        group=[r for r in raw if r['class']==t['class'] and r['seed']==t['seed'] and r['role']=='query']
        count=0
        for r in group:
            b=by[t['class'],t['seed'],r['image'],'tta_only']; z=by[t['class'],t['seed'],r['image'],t['arm']]
            count+=labels[t['class'],r['image']]==t['label'] and (b['score']>b['threshold'])==t['tta_positive'] and (z['score']>z['threshold'])==t['arm_positive']
        if count!=t['count']: raise ValueError('TRANSITION_MISMATCH')
    # 12 group-stratified samples, independently interpolate source features with NumPy.
    max_feature=0.; sampled=0
    def load_feature(path): return np.load(p/paths[path]['file'])['features']
    for c,seed in sorted({(r['class'],r['seed']) for r in raw}):
        r=next(r for r in raw if r['class']==c and r['seed']==seed and r['role']=='query'); rid=r['id']; q=load_feature(r['image']); qgrid=r['grid']; blocks=r['bank_blocks']; refs=[load_feature(b['path']) for b in blocks]
        for j in np.flatnonzero(grids[rid+'_score_keep'])[:32]:
            qf=[interp(q[v],qgrid,j,o) for v,o in enumerate(OFFSETS)]; assert np.allclose(qf[0],q[0,j]/np.linalg.norm(q[0,j]),atol=1e-6); qd=np.array(qf[1:])-qf[0]
            for name,ind in [('matched',grids[rid+'_index'][j]),('secondsource',grids[rid+'_second_index'][j]),('wronghalf',grids[rid+'_wrong_index'][j])]:
                bi=next(i for i,b in enumerate(blocks) if b['offset']<=ind<b['offset']+b['count']); b=blocks[bi]; h,w=b['grid']; local=int(ind)-b['offset']; refindex=(local//(w-1))*w+local%(w-1); rf=[interp(refs[bi][v],(h,w),refindex,o) for v,o in enumerate(OFFSETS)]; delta=np.array(rf[1:])-rf[0];
                if name=='matched': max_feature=max(max_feature,abs(float(.5*np.sum((qf[0]-rf[0])**2))-float(grids[rid+'_phase0'][j])))
                if name=='secondsource':
                    aa=int(grids[rid+'_index'][j]); assert not (b['offset']<=aa<b['offset']+b['count']); assert float(grids[rid+'_gap'][j])>=-2e-5
                value=float(np.mean(np.sum((qd-delta)**2,axis=1))); max_feature=max(max_feature,abs(value-float(grids[rid+'_'+name][j])))
            value=float(np.mean(np.sum(qd**2,axis=1))); max_feature=max(max_feature,abs(value-float(grids[rid+'_querydrift'][j]))); sampled+=1
    if max_feature>2e-5: raise ValueError('FEATURE_RECONSTRUCTION_MISMATCH '+str(max_feature))
    controls=['tta_querydrift','tta_wronghalf','tta_secondsource','tta_rematchmean','tta_fixedmean','tta_phase0']
    classes=sorted({m['class'] for m in metrics}); seeds=sorted({m['seed'] for m in metrics}); arms=['tta_only','tta_matched']+controls
    ix={(m['class'],m['seed'],m['arm']):m for m in metrics}
    def aggregate(arm,seed=None):
        mm=[ix[c,s,arm] for c in classes for s in seeds if seed is None or s==seed]; return {'auroc':float(np.mean([x['auroc'] for x in mm])),'ap':float(np.mean([x['average_precision'] for x in mm])),'fp':float(np.mean([x['fp'] for x in mm])*len(classes)),'fn':float(np.mean([x['fn'] for x in mm])*len(classes))}
    agg={arm:aggregate(arm) for arm in arms}; base=agg['tta_only']; cand=agg['tta_matched']; bestauc=max(agg[x]['auroc'] for x in controls); besterr=min(agg[x]['fp']+agg[x]['fn'] for x in controls)
    seedauc=sum(aggregate('tta_matched',s)['auroc']>aggregate('tta_only',s)['auroc'] for s in seeds)
    seederr=sum(sum(aggregate('tta_matched',s)[k] for k in ['fp','fn'])<sum(aggregate('tta_only',s)[k] for k in ['fp','fn']) for s in seeds)
    rp=protocol['screen_decision']['ranking_path']; up=protocol['screen_decision']['utility_path']; fe=cand['fp']-base['fp']; ne=cand['fn']-base['fn']; ca=cand['auroc']-base['auroc']; ce=(base['fp']+base['fn'])-(cand['fp']+cand['fn'])
    ranking={'auc_gain':ca>=rp['auroc_gain_vs_tta_min'],'ap_loss':base['ap']-cand['ap']<=rp['ap_loss_vs_tta_max'],'best_control_auc_gain':cand['auroc']-bestauc>=rp['auroc_gain_vs_best_control_min'],'fp_increase':fe<=rp['fp_increase_per48_max'],'fn_increase':ne<=rp['fn_increase_per48_max'],'seed_auc':seedauc>=rp['reference_seeds_with_positive_auroc_gain_min']}
    utility={'total_error_reduction':ce>=up['total_fp_fn_reduction_vs_tta_min'],'fp_increase':fe<=up['fp_increase_per48_max'],'fn_increase':ne<=up['fn_increase_per48_max'],'best_control_error':besterr-(cand['fp']+cand['fn'])>=up['total_error_reduction_vs_best_control_min'],'auc_loss':-ca<=up['auroc_loss_vs_tta_max'],'seed_error':seederr>=up['reference_seeds_with_lower_total_error_min']}
    out={'status':'PASS','sealed_files':len(seal['files']),'source_pins_checked':len(protocol['sources'])+len(normal['sources']),'transitions_checked':len(transitions),'features':len(manifest),'rows':len(raw),'max_pool_error':max_pool,'max_score_error':max_score,'max_param_error':max_param,'max_metric_error':max_metric,'feature_groups':12,'feature_coordinates':sampled,'max_feature_error':max_feature,'aggregates':agg,'ranking_path':ranking,'utility_path':utility,'screen_supported':all(ranking.values()) or all(utility.values()),'seed_positive_auc':seedauc,'seed_error_improvement':seederr,'limitations':'Saved features only; no independent encoder, preprocessing, FAISS, or GT reconstruction. Gate calculations require separate preregistered protocol verification.'}
    Path(a.output).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out))
if __name__=='__main__': main()
