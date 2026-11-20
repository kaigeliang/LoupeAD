"""Post-seal detection audit on the original historical cohort and GT grids."""
import argparse,csv,gzip,json
from pathlib import Path
import numpy as np
from run import read,save,sha,load,top,NEW,CONTROL

def evaluate(root):
    p=read(root/'protocol.json');out=root/'attempt01';seal=read(out/'prediction_seal.json')
    assert p['status']=='FROZEN' and p['new_arms']==list(NEW) and p['controls']==list(CONTROL)
    assert p['classes']==['capsules','cashew'] and p['conditions']==['clean','dim','bright','rotate_plus','rotate_minus','blur','combined']
    assert seal['GT_decodes']==seal['encoder_forwards']==seal['optimizer_updates']==0
    assert seal['status']=='SEALED_PRE_EVALUATION' and seal['protocol_sha256']==sha(root/'protocol.json')
    assert seal['contract_sha256']==sha(root/'contract.json')
    for f,h in read(root/'contract.json')['files'].items():assert sha(root/f)==h
    for f,h in seal['files'].items():assert sha(out/f)==h
    for f,h in read(out/'array_manifest.json').items():assert sha(out/f)==h
    for f,h in seal['bindings'].items():assert sha(f)==h
    oldroot=Path(p['frozen_root']);old=oldroot/'attempt01';op=read(oldroot/'protocol.json');parent=Path(op['parent'])
    assert sha(parent/'cohort.json')==op['parent_sha256']['cohort.json'];co=read(parent/'cohort.json');sources={r['id']:r for r in co['samples']}
    oldseal=read(old/'prediction_seal.json');olds=read(old/'predictions.json');oldkey={(r['id'],r['condition']):r for r in olds}
    assert sha(old/'evaluation/receipt.json')==p['frozen_evaluation_receipt_sha256']
    er=read(old/'evaluation/receipt.json');assert er['seal_sha256']==p['frozen_seal_sha256']
    assert sha(old/'evaluation/per_image.csv.gz')==er['outputs']['per_image.csv.gz']
    oldcsv={}
    with gzip.open(old/'evaluation/per_image.csv.gz','rt') as f:
        for r in csv.DictReader(f):oldcsv[r['id'],r['condition'],r['arm']]=r
    acquisition=Path(op['acquisition']);ar=read(acquisition/'evaluation/receipt.json')
    assert sha(acquisition/'evaluation/receipt.json')==op['acquisition_sha256']['evaluation/receipt.json']
    amap={(r['id'],r['condition']):r for r in read(acquisition/'predictions.json')}
    predictions=read(out/'predictions.json');tau=read(out/'thresholds.json');arms=list(CONTROL)+list(NEW);rows=[];gtbind={}
    assert len(predictions)==936
    assert {(r['id'],r['condition']) for r in predictions}==set(oldkey)
    for cls in p['classes']:
        cal=[r for r in predictions if r['role']=='cal' and r['class_name']==cls];assert len(cal)==20
        assert all(sources[r['id']]['label']==0 for r in cal)
        for arm in NEW:assert abs(tau[cls][arm]-float(np.quantile([r['scores'][arm] for r in cal],.95,method='linear')))<1e-12
    for r in predictions:
        assert r['role']==sources[r['id']]['role'] and r['class_name']==sources[r['id']]['class_name']
        assert r['role']==oldkey[r['id'],r['condition']]['role'] and r['class_name']==oldkey[r['id'],r['condition']]['class_name']
        z=load(out/r['file']);maps=z['maps'];k=max(1,maps.shape[1]//100)
        for j,arm in enumerate(NEW):assert abs(top(maps[j])-r['scores'][arm])<1e-12
        if r['role']=='cal':continue
        id=r['id'];cond=r['condition'];cls=r['class_name'];label=int(sources[id]['label'])
        f='masks/'+Path(amap[id,cond]['file']).name;assert sha(acquisition/'evaluation'/f)==ar['outputs'][f];gtbind[f]=ar['outputs'][f]
        gt=load(acquisition/'evaluation'/f);frac=gt['gt_fraction'];valid=gt['valid_fraction'];assert len(frac)==maps.shape[1]
        for arm in arms:
            score=r['scores'][arm];threshold=tau[cls][arm];alarm=score>threshold
            if arm in CONTROL:
                original=oldcsv[id,cond,arm];support=original['support_GT']=='True';validsupport=original['valid_support_GT']=='True';indices=[]
                if arm=='raw_two_layer':alarm=alarm or r['scores']['official']>tau[cls]['official']
                assert alarm==(original['alarm']=='True') and label==int(original['label'])
            else:
                m=maps[NEW.index(arm)];indices=np.argsort(-m,kind='stable')[:k].tolist();support=bool((frac[indices]>0).any());validsupport=bool(((frac[indices]>0)&(valid[indices]==1)).any())
            rows.append(dict(id=id,condition=cond,class_name=cls,arm=arm,label=label,score=score,threshold=threshold,alarm=bool(alarm),support_GT=support,valid_support_GT=validsupport,top_indices=indices,GT_assessable=bool(not label or (frac>0).any())))
    key={(r['id'],r['condition'],r['arm']):r for r in rows};conditions=p['conditions'];summary=[];comparisons=[];changes=[]
    for cls in p['classes']+['pooled']:
        for condition in conditions+['nonclean','all']:
            for arm in arms:
                rs=[r for r in rows if r['arm']==arm and (cls=='pooled' or cls==r['class_name']) and (condition=='all' or (r['condition']!='clean' if condition=='nonclean' else r['condition']==condition))]
                summary.append(dict(class_name=cls,condition=condition,arm=arm,normal=sum(not r['label'] for r in rs),anomaly=sum(r['label'] for r in rs),FP=sum(not r['label'] and r['alarm'] for r in rs),FN=sum(r['label'] and not r['alarm'] for r in rs),new_FP_vs_clean=sum(not r['label'] and r['alarm'] and not key[r['id'],'clean',arm]['alarm'] for r in rs),new_FN_vs_clean=sum(r['label'] and not r['alarm'] and key[r['id'],'clean',arm]['alarm'] for r in rs)))
    for arm in NEW:
        for control in CONTROL:
            for scope in ['clean','nonclean','all']:
                rs=[r for r in rows if r['arm']==arm and (scope=='all' or (r['condition']!='clean' if scope=='nonclean' else r['condition']=='clean'))]
                d=dict(arm=arm,control=control,scope=scope,new_FP=0,removed_FP=0,new_FN=0,rescued_FN=0,GT_rescues=0,nonGT_rescues=0,GT_unassessable_rescues=0,GT_losses=0,GT_unassessable_losses=0,kept_ordinary_rescues=0,total_ordinary_rescues=0)
                for r in rs:
                    q=key[r['id'],r['condition'],control];o=key[r['id'],r['condition'],'ordinary_top'];b=key[r['id'],r['condition'],'official']
                    if r['label'] and o['alarm'] and not b['alarm']:
                        d['total_ordinary_rescues']+=1;d['kept_ordinary_rescues']+=int(r['alarm'])
                    if r['alarm']==q['alarm']:continue
                    kind=('rescued_FN' if r['alarm'] else 'new_FN') if r['label'] else ('new_FP' if r['alarm'] else 'removed_FP');d[kind]+=1
                    if kind=='rescued_FN':
                        d['GT_rescues']+=int(r['support_GT']);d['nonGT_rescues']+=int(r['GT_assessable'] and not r['support_GT']);d['GT_unassessable_rescues']+=int(not r['GT_assessable'])
                    if kind=='new_FN':d['GT_losses']+=int(q['support_GT']);d['GT_unassessable_losses']+=int(not q['GT_assessable'])
                    if scope=='all':changes.append(dict(**r,control=control,transition=kind,control_score=q['score'],control_threshold=q['threshold'],control_GT=q['support_GT']))
                comparisons.append(d)
    c=next(d for d in comparisons if d['arm']=='local_contraction' and d['control']=='ordinary_top' and d['scope']=='nonclean')
    clean=next(d for d in comparisons if d['arm']=='local_contraction' and d['control']=='ordinary_top' and d['scope']=='clean')
    assert c['total_ordinary_rescues']==41
    gates=dict(shift_FP_reduced_without_new_FP=c['removed_FP']>0 and c['new_FP']==0,shift_no_new_FN=c['new_FN']==0,all_41_rescues_retained=c['kept_ordinary_rescues']==41,clean_no_new_FP_FN=clean['new_FP']==0 and clean['new_FN']==0)
    worst={};common=[]
    for arm in arms:
        ids=sorted({r['id'] for r in rows});worst[arm]={name:sum(any(key[i,cond,arm]['alarm']!=bool(label) for cond in conditions) for i in ids if sources[i]['label']==label) for name,label in [('FP_sources',0),('FN_sources',1)]}
        good=[i for i in ids if key[i,'clean',arm]['alarm']==bool(sources[i]['label']) and key[i,'clean','ordinary_top']['alarm']==bool(sources[i]['label'])]
        for a in [arm,'ordinary_top']:
            rs=[key[i,cond,a] for i in good for cond in conditions if cond!='clean'];common.append(dict(candidate=arm,arm=a,normal_sources=sum(not sources[i]['label'] for i in good),anomaly_sources=sum(sources[i]['label'] for i in good),FP=sum(not r['label'] and r['alarm'] for r in rs),FN=sum(r['label'] and not r['alarm'] for r in rs)))
    ev=out/'evaluation';ev.mkdir();save(ev/'summary.json',dict(status='GO_SMALL_EXPOSED_PILOT' if all(gates.values()) else 'NO_GO_FIXED_RECIPE',gates=gates,summary=summary,comparisons=comparisons,worst=worst,common_clean=common))
    save(ev/'rows.json',rows);save(ev/'changes.json',changes)
    save(ev/'receipt.json',dict(status='PASS_A_EVALUATION',prediction_seal_sha256=sha(out/'prediction_seal.json'),new_GT_decodes=0,GT_grid_hashes=gtbind,outputs={f.name:sha(f) for f in ev.glob('*.json')}))
    print(json.dumps(dict(gates=gates,main_vs_ordinary=c,summary=[s for s in summary if s['class_name']=='pooled' and s['condition'] in ['clean','nonclean']]),indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args();evaluate(args.root)
