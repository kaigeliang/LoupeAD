"""Post-seal frozen MPDD factorial, calibration influence and pre-update risk audit.
Uses existing predictions only. No model imports, fitting, or extra inference.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score
from mpdd_confirmation import read,write,sha

def flips(a,b):
    a=np.asarray(a,bool);b=np.asarray(b,bool)
    return dict(old=int(a.sum()),new=int(b.sum()),gain=int((~a&b).sum()),loss=int((a&~b).sum()),net=int(b.sum()-a.sum()),n=len(a))
def auc(y,s):
    return float(roc_auc_score(y,s)) if len(set(y))==2 else None

def main(run):
    started=time.monotonic();assert read(run/'pipeline_status.json')['status']=='COMPLETE'
    protocol=read(run/'mechanism_protocol.json');seal=read(run/'prediction_seal.json');pred=run/'predictions'
    for p,h in seal['files'].items():assert sha(pred/p)==h,p
    primary=read(run/'evaluation.json');qual=read(run/'qualification.json');index=read(pred/'index.json');records=[];prediction=[];regions_saved=[];monotone_max=-float('inf')
    for c,spec in qual['classes'].items():
        images=spec['test'];is_anomaly=np.array([p in spec['masks'] for p in images]);gt={}
        for i,p in enumerate(images):
            if p in spec['masks']:
                mask=np.asarray(Image.open(run/'data/raw'/spec['masks'][p]).convert('L'))>0;gt[i]=label(mask,np.ones((3,3)))
        tdata=read(pred/f'{c}_thresholds.json');thresholds=tdata['thresholds']
        for seed in range(3):
            selected={k:[r for r in index if r['class_name']==c and r['seed']==seed and r['k']==k] for k in [1,4]}
            for rr in selected.values():assert [r['image'] for r in rr]==images
            scores={k:np.array([r['score'] for r in rr]) for k,rr in selected.items()}
            assert np.max(scores[4]-scores[1])<=2e-6
            ts={k:np.array(thresholds[f'{seed}:{k}']) for k in [1,4]};assert np.all(ts[4]<=ts[1]+2e-6)
            vals={1:[],4:[]};region_image=[];features=[]
            for i,p in enumerate(images):
                maps={k:np.load(pred/selected[k][i]['map']) for k in [1,4]};difference=float(np.max(maps[4]-maps[1]));monotone_max=max(monotone_max,difference);assert difference<=2e-6,(c,seed,p,difference)
                excess=np.maximum(maps[1]-ts[1][1],0).ravel();n=max(1,int(len(excess)*.01));total=float(excess.sum(dtype=np.float64))
                concentration=float(np.partition(excess,len(excess)-n)[-n:].sum(dtype=np.float64)/total) if total>0 else None
                features.append(dict(image=p,concentration=concentration,low_map_margin=-float(maps[1].max()-ts[1][1]),low_image_margin=-float(scores[1][i]-ts[1][0])))
                if i in gt:
                    cc,nregion=gt[i]
                    for k,m in maps.items():
                        up=cv2.resize(m,(cc.shape[1],cc.shape[0]),interpolation=cv2.INTER_LINEAR)
                        for region in range(1,nregion+1):
                            vv=up[cc==region];critical=[float(vv.max()),float(np.partition(vv,(len(vv)-1)//2)[(len(vv)-1)//2])];vals[k].append(critical)
                            regions_saved.append(dict(class_name=c,seed=seed,k=k,image=p,region=region,area=len(vv),max=critical[0],lower_median=critical[1]))
                    region_image.extend([i]*nregion)
            vals={k:np.array(v) for k,v in vals.items()};ri=np.array(region_image);cells={};bits={}
            for response in [1,4]:
                for threshold in [1,4]:
                    key=f'r{response}_t{threshold}';alerts=scores[response]>ts[threshold][0];b={}
                    for j,criterion in enumerate(['any','half']):
                        hit=vals[response][:,j]>ts[threshold][1];b['always_'+criterion]=hit;b['gated_'+criterion]=hit&alerts[ri]
                    bits[key]=b;cells[key]=dict(normal_alerts=int(alerts[~is_anomaly].sum()),anomaly_alerts=int(alerts[is_anomaly].sum()),regions={name:int(hit.sum()) for name,hit in b.items()})
            changes={key:{name:flips(bits['r1_t1'][name],b[name]) for name in b} for key,b in bits.items()}
            pr=next(r for r in primary['results'] if r['class_name']==c and r['seed']==seed)
            for name in bits['r1_t1']:
                for key in ['gain','loss','net']:assert changes['r4_t4'][name][key]==pr['regions'][name][key],(c,seed,name,key)
            ca={k:np.array(tdata['calibration'][str(seed)][str(k)]) for k in [1,4]};assert all(v.shape==(20,2) for v in ca.values())
            assert np.all(ca[4]<=ca[1]+2e-6)
            nominal_gain={name:~bits['r1_t1'][name]&bits['r4_t4'][name] for name in bits['r1_t1']};nominal_loss={name:bits['r1_t1'][name]&~bits['r4_t4'][name] for name in bits['r1_t1']}
            robust_gain={name:v.copy() for name,v in nominal_gain.items()};robust_loss={name:v.copy() for name,v in nominal_loss.items()};loo=[]
            for omitted in range(20):
                tt={k:np.delete(ca[k],omitted,axis=0).max(axis=0) for k in [1,4]};bb={};aa={}
                for k in [1,4]:
                    aa[k]=scores[k]>tt[k][0];bb[k]={}
                    for j,criterion in enumerate(['any','half']):
                        hit=vals[k][:,j]>tt[k][1];bb[k]['always_'+criterion]=hit;bb[k]['gated_'+criterion]=hit&aa[k][ri]
                ff={name:flips(bb[1][name],bb[4][name]) for name in bb[1]}
                for name in ff:robust_gain[name]&=~bb[1][name]&bb[4][name];robust_loss[name]&=bb[1][name]&~bb[4][name]
                loo.append(dict(omitted=spec['calibration'][omitted],thresholds={str(k):v.tolist() for k,v in tt.items()},regions=ff,normal=flips(aa[1][~is_anomaly],aa[4][~is_anomaly]),anomaly=flips(aa[1][is_anomaly],aa[4][is_anomaly])))
            eligible=np.zeros(len(images),bool);lost=np.zeros(len(images),bool)
            for i,a,b in zip(ri,bits['r1_t1']['always_half'],bits['r4_t4']['always_half']):eligible[i]|=a;lost[i]|=a and not b
            risk_rows=[dict(f,outcome_loss=bool(lost[i])) for i,f in enumerate(features) if eligible[i]]
            valid=[r for r in risk_rows if r['concentration'] is not None];y=[r['outcome_loss'] for r in valid];nloss=sum(y);nret=len(y)-nloss
            prediction.append(dict(class_name=c,seed=seed,eligible=len(risk_rows),undefined=len(risk_rows)-len(valid),loss=nloss,retained=nret,stable_cell=nloss>=5 and nret>=5,auroc={name:auc(y,[r[name] for r in valid]) for name in ['concentration','low_map_margin','low_image_margin']},rows=risk_rows))
            records.append(dict(class_name=c,seed=seed,thresholds={str(k):v.tolist() for k,v in ts.items()},factorial=cells,changes_from_original=changes,normal_count=int((~is_anomaly).sum()),anomaly_count=int(is_anomaly.sum()),calibration=dict(threshold_drop=(ts[1]-ts[4]).tolist(),normal_response_drop_median=np.median(ca[1]-ca[4],axis=0).tolist(),normal_response_drop_max=np.max(ca[1]-ca[4],axis=0).tolist()),loo=loo,robust_nominal_gain={n:int(v.sum()) for n,v in robust_gain.items()},robust_nominal_loss={n:int(v.sum()) for n,v in robust_loss.items()}))
            print('MECHANISM',c,seed,prediction[-1]['auroc'],flush=True);assert time.monotonic()-started<1800
    macro={};stable_classes=set()
    for seed in range(3):
        rr=[r for r in prediction if r['seed']==seed and r['stable_cell']];stable_classes.update(r['class_name'] for r in rr)
        macro[str(seed)]={name:float(np.mean([r['auroc'][name] for r in rr])) if rr else None for name in ['concentration','low_map_margin','low_image_margin']};macro[str(seed)]['classes']=[r['class_name'] for r in rr]
    supported=len(stable_classes)>=3 and all(v['concentration'] is not None and v['concentration']>max(v['low_map_margin'],v['low_image_margin']) for v in macro.values())
    aggregate={}
    for seed in range(3):
        rr=[r for r in records if r['seed']==seed];aggregate[str(seed)]={}
        for name in ['always_any','always_half','gated_any','gated_half']:
            aggregate[str(seed)][name]=dict(nominal={key:sum(r['changes_from_original']['r4_t4'][name][key] for r in rr) for key in ['gain','loss','net']},robust_gain=sum(r['robust_nominal_gain'][name] for r in rr),robust_loss=sum(r['robust_nominal_loss'][name] for r in rr),single_omission_net_min=min(sum(q['changes_from_original']['r4_t4'][name]['net'] for q in rr)-r['changes_from_original']['r4_t4'][name]['net']+min(x['regions'][name]['net'] for x in r['loo']) for r in rr),single_omission_net_max=max(sum(q['changes_from_original']['r4_t4'][name]['net'] for q in rr)-r['changes_from_original']['r4_t4'][name]['net']+max(x['regions'][name]['net'] for x in r['loo']) for r in rr),sum_class_loo_net_min=sum(min(x['regions'][name]['net'] for x in r['loo']) for r in rr),sum_class_loo_net_max=sum(max(x['regions'][name]['net'] for x in r['loo']) for r in rr))
    write(run/'mechanism_region_statistics.json',regions_saved)
    write(run/'mechanism_result.json',dict(status='COMPLETE',protocol_sha256=sha(run/'mechanism_protocol.json'),code_sha256=sha(__file__),prediction_seal_sha256=sha(run/'prediction_seal.json'),monotonicity_max_map_increase=monotone_max,records=records,prediction=prediction,predictor_macro_stable=macro,predictor_support_gate='PRELIMINARY_DESCRIPTIVE_SUPPORT' if supported else 'NO_ADDED_PREDICTIVE_VALUE_ESTABLISHED',aggregate=aggregate,cpu_seconds=time.monotonic()-started,new_model_forwards=0,training_steps=0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--wait',action='store_true');args=p.parse_args()
    expected_code=sha(__file__);expected_protocol=sha(args.run/'mechanism_protocol.json')
    write(args.run/'mechanism_launch.json',dict(time=time.time(),code_sha256=expected_code,protocol_sha256=expected_protocol,prediction_seal_exists_at_launch=(args.run/'prediction_seal.json').exists()))
    if args.wait:
        deadline=time.monotonic()+7200
        while True:
            status=read(args.run/'pipeline_status.json') if (args.run/'pipeline_status.json').exists() else {}
            if status.get('status')=='COMPLETE':break
            if status.get('status')=='STOPPED':raise RuntimeError('Primary pipeline stopped: '+str(status))
            assert time.monotonic()<deadline,'Wait budget exceeded'
            time.sleep(20)
    assert sha(__file__)==expected_code and sha(args.run/'mechanism_protocol.json')==expected_protocol
    main(args.run)
