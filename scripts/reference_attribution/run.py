"""Source attribution on sealed RIA arrays; execution disabled by default."""
import csv, hashlib, json, os, time
os.environ['CUDA_VISIBLE_DEVICES']=''
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='6'
from pathlib import Path
import numpy as np
from .core import validate_arrays, image_metrics, occupancy, pixel_contributions, stratified_image_bootstrap_difference, distribution, geometry

ROOT=Path(__file__).resolve().parents[2]
PAIR_COUNT=3032
PINNED=ROOT/'research/outputs/reference_influence_audit_v1'
CONTRACT=ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'
DATA={'visa_old':Path('/data/disk1/home/kgliang033/projects/aiaa3201/data/visa_course/raw'),
      'visa_new':Path('/data/disk1/home/kgliang033/projects/aiaa3201-member-b-baselines/data/visa12/raw'),
      'mvtec_ad':Path('/data/disk1/home/kgliang033/projects/aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw')}

def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def dump(p,value): Path(p).write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
def top1(x):
    a=x.ravel(); k=max(1,int(a.size*.01));return float(np.partition(a,a.size-k)[-k:].mean())
def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def qualify(run,check=lambda:None):
    """Complete sealed identity check. No RGB, mask, encoder, or FAISS access."""
    run=Path(run); seal=read(run/'seal.json'); pinned=read(PINNED/'seal.json')
    if seal!=pinned or seal['status']!='PREDICTIONS_SEALED': raise ValueError('Pinned prediction seal differs')
    for n,h in seal['files'].items():
        if sha(run/n)!=h: raise ValueError('Bad sealed file '+n)
    for n in ('image_evaluation_seal.json','pixel_evaluation_seal.json'):
        if sha(run/n)!=sha(PINNED/n):raise ValueError('Evaluation seal differs: '+n)
    ies=read(run/'image_evaluation_seal.json'); pes=read(run/'pixel_evaluation_seal.json')
    if ies['prediction_seal_sha256']!=sha(run/'seal.json') or pes['prediction_seal_sha256']!=sha(run/'seal.json'):raise ValueError('Evaluation linkage')
    for n,h in ies['files'].items():
        if sha(run/n)!=h:raise ValueError('Image evaluation changed')
    if sha(run/'pixel_evaluation.json')!=pes['pixel_evaluation.json']:raise ValueError('Pixel evaluation changed')
    cal=read(run/'calibration_seal.json')
    if cal['status']!='CALIBRATION_SEALED_BEFORE_TEST' or cal['thresholds_sha256']!=sha(run/'thresholds.json') or cal['calibration_predictions_sha256']!=sha(run/'calibration_predictions.json'): raise ValueError('Calibration seal')
    if sha(CONTRACT)!=seal['bindings']['contract']:raise ValueError('Contract identity')
    contract=read(CONTRACT); records=read(run/'predictions.json'); thresholds=read(run/'thresholds.json')
    expected={(s['dataset'],s['class_name'],im,role) for s in contract['scope'] for role in ('calibration','test') for im in s[role]}
    ids=[(r['dataset'],r['class_name'],r['image'],r['role']) for r in records]
    if len(records)!=459 or len(set(ids))!=459 or len({r['map'] for r in records})!=459 or set(ids)!=expected:raise ValueError('Cohort identity')
    if sum(r['role']=='test' for r in records)!=379:raise ValueError('Role count')
    for s in contract['scope']:
        ck=s['dataset']+'/'+s['class_name']; t=thresholds[ck]
        if t['references']!=sorted(s['reference']):raise ValueError('Source order')
        calrows=[r for r in records if r['dataset']==s['dataset'] and r['class_name']==s['class_name'] and r['role']=='calibration']
        if len(calrows)!=20 or not np.array_equal(np.quantile([r['scores'] for r in calrows],.95,axis=0,method='linear'),np.asarray(t['thresholds'])):raise ValueError('q95 mismatch')
    for r in records:
        check()
        path=(run/r['map']).resolve()
        if path.parent!=(run/'maps').resolve() or sha(path)!=r['map_sha256']:raise ValueError('Map hash/path')
        with np.load(path,allow_pickle=False) as z:
            validate_arrays(z)
            if not np.allclose([top1(z['full'])]+[top1(a) for a in z['loo']],r['scores'],atol=1e-12,rtol=0):raise ValueError('Saved score/grid mismatch')
    return contract,records,thresholds

def gt_path(dataset,relative):
    p=Path(relative)
    if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe GT path')
    if dataset=='mvtec_ad': return DATA['mvtec_ad']/p
    a=DATA['visa_old']/p
    return a if a.exists() else DATA['visa_new']/p

def execute(run,out,execution_contract):
    # A future explicit authorization must be documented in a separate immutable execution contract.
    permit=read(execution_contract)
    if permit.get('execution_permitted') is not True or not permit.get('user_authorization') or permit.get('plan')!='reference_contribution_attribution_v1':raise PermissionError('Real attribution is disabled pending explicit execution authorization')
    if Path(run).resolve()!=Path(permit['run']).resolve() or Path(out).resolve()!=Path(permit['output']).resolve():raise PermissionError('Run/output not bound')
    if sha(Path(__file__))!=permit['runner_sha256'] or sha(ROOT/'scripts/reference_attribution/core.py')!=permit['core_sha256']:raise PermissionError('Source not bound')
    start=time.monotonic(); budget=permit['budget']; deadline=float(budget['wall_seconds']);
    if int(budget['cpu_threads'])!=6 or not (0<deadline<=1800) or not (0<int(budget['max_rss_gib'])<=8) or not (0<int(budget['max_output_gib'])<=2):raise ValueError('Budget exceeds frozen ceiling')
    os.environ['CUDA_VISIBLE_DEVICES']=''; out=Path(out); out.mkdir(parents=True,exist_ok=False)
    def check():
        import resource,sys
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        if time.monotonic()-start>deadline or rss>int(budget['max_rss_gib'])*2**30:raise RuntimeError('Budget exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>int(budget['max_output_gib'])*2**30:raise RuntimeError('Output budget exceeded')
    contract,records,thresholds=qualify(run,check); check(); run=Path(run)
    index={(s['dataset'],s['class_name']):s for s in contract['scope']}; image=[]; patch=[]; cases=[]; normal=[]
    pairs=read(run/'paired_changes.json'); pair_index={(x['dataset'],x['class_name'],x['image'],x['source'],x['threshold_mode']):x for x in pairs}
    if len(pairs)!=PAIR_COUNT or len(pair_index)!=PAIR_COUNT:raise ValueError('Pair count')
    # Seal qualification occurs before mask read. Metadata contains labels but no RGB is opened.
    import cv2
    cv2.setNumThreads(1)
    for r in records:
        check();ds,cl,img,role=(r[k] for k in ('dataset','class_name','image','role')); sc=index[ds,cl]; asset=sc['expected_assets'][img]; ck=ds+'/'+cl; scores=np.asarray(r['scores']); t=thresholds[ck]['thresholds']; base=bool(scores[0]>t[0]); y=asset['label'] if role=='test' else None
        group=None if y is None else ('TP' if base else 'FN') if y else ('FP' if base else 'TN')
        with np.load(run/r['map'],allow_pickle=False) as z:
            g=geometry(asset['size_wh'],z['full'].shape); m=image_metrics(z)
            row=dict(dataset=ds,class_name=cl,image=img,role=role,error_group=group,full_score=float(scores[0]),scores=scores.tolist(),thresholds=t,threshold_shifts=[float(x-t[0]) for x in t[1:]],delta_score=(scores[1:]-scores[0]).tolist(),top_jaccard=r['top_jaccard'] if m['top_valid'] else [None]*4,keep_rank_correlation=r['keep_rank_correlation'],geometry=g,**m)
            image.append(row)
            if role=='test':
                case_patch=[]
                if y:
                    path=gt_path(ds,asset['mask'])
                    if sha(path)!=asset['mask_sha256']:raise ValueError('GT hash mismatch')
                    mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
                    if mask is None or tuple(mask.shape)!=tuple(asset['size_wh'][::-1]):raise ValueError('GT decode/geometry')
                    mask=(mask>0).astype(np.uint8)
                    if not mask.any():raise ValueError('Empty anomaly GT')
                else: mask=None
                if mask is None:
                    for v in pixel_contributions(z,np.zeros(z['full'].shape,dtype=float)):
                        if v['bin']=='zero':
                            flat={k:json.dumps(val,allow_nan=False) if isinstance(val,dict) else val for k,val in v.items()}
                            normal.append(dict(dataset=ds,class_name=cl,image=img,error_group=group,control='normal_no_GT',**flat))
                if mask is not None:
                    for method in ('area','nearest'):
                        occ,_=occupancy(mask,z['full'].shape,method)
                        for p in pixel_contributions(z,occ):
                            # Complex distributions are encoded as JSON in CSV, never pooled as patches.
                            flat={k:json.dumps(v,allow_nan=False) if isinstance(v,dict) else v for k,v in p.items()}
                            patch_row=dict(dataset=ds,class_name=cl,image=img,error_group=group,projection=method,**flat)
                            patch.append(patch_row);case_patch.append(patch_row)
                for i in range(4):
                    for mode,threshold in [('own',t[i+1]),('fixed_k4',t[0])]:
                        pred=bool(scores[i+1]>threshold); frozen=pair_index[ds,cl,img,i,mode]
                        if (frozen['label'],frozen['baseline_pred'],frozen['loo_pred'])!=(y,int(base),int(pred)) or abs(frozen['score_increase']-float(scores[i+1]-scores[0]))>1e-12:raise ValueError('Pair disagreement')
                        event=('rescue' if pred else 'lost_tp') if y and pred!=base else ('new_fp' if pred else 'removed_fp') if not y and pred!=base else None
                        if event in ('rescue','lost_tp','new_fp'):
                            cases.append(dict(dataset=ds,class_name=cl,image=img,source=i,mode=mode,event=event,base_score=float(scores[0]),loo_score=float(scores[i+1]),base_threshold=t[0],loo_threshold=threshold,mask_applicable=bool(y),map=r['map'],image_attribution=row,source_patch_attribution=[v for v in case_patch if v['source']==i]))
    groups=[]; boot=[]; correlations=[]; patch_groups=[]; projection_sensitivity=[]
    from scipy.stats import spearmanr
    def metric_values(row):
        result={'full_score':row['full_score'],'top_max_share':row['top_max_share'], 'top_entropy':row['top_entropy']}
        for name in ('mean','median','q90','q95'):
            result['keep_margin_'+name]=row['keep_margin'][name];result['top_margin_'+name]=row['top_margin'][name]
        for i in range(4):
            for key,field in [('kept_winner_share','kept_winner_share'),('top_winner_share','top_winner_share'),('delta_score','delta_score'),('threshold_shift','threshold_shifts'),('top_jaccard','top_jaccard'),('keep_rank_correlation','keep_rank_correlation')]:
                vals=row[field];result[f'{key}_{i}']=vals[i] if vals is not None else None
        return result
    for ds,cl in index:
        local=[r for r in image if (r['dataset'],r['class_name'],r['role'])==(ds,cl,'test')]
        for grp in ('TN','FP','TP','FN'):
            sub=[r for r in local if r['error_group']==grp]
            names=metric_values(local[0])
            for name in names:
                values=[metric_values(r)[name] for r in sub];groups.append(dict(dataset=ds,class_name=cl,error_group=grp,metric=name,**distribution([v for v in values if v is not None])))
        for a,b in (('FP','TN'),('FN','TP')):
            for name in metric_values(local[0]):
                aa=[metric_values(r)[name] for r in local if r['error_group']==a and metric_values(r)[name] is not None];bb=[metric_values(r)[name] for r in local if r['error_group']==b and metric_values(r)[name] is not None]
                boot.append(dict(dataset=ds,class_name=cl,group_a=a,group_b=b,metric=name,**stratified_image_bootstrap_difference(aa,bb,check=check)))
        for grp in ('TN','FP','TP','FN'):
            sub=[r for r in local if r['error_group']==grp]
            for i in range(4):
                values=np.asarray([r['delta_score'][i] for r in sub],float)
                if len(values):
                    rng=np.random.default_rng(20261109); means=[]
                    for iteration in range(2000):
                        if iteration%100==0:check()
                        means.append(rng.choice(values,len(values),replace=True).mean())
                    means=np.asarray(means)
                    ci=np.quantile(means,[.025,.975]).tolist()
                else:ci=None
                boot.append(dict(dataset=ds,class_name=cl,group_a=grp,group_b='paired_full_to_loo',metric=f'delta_score_{i}',n_a=len(values),n_b=len(values),difference=float(values.mean()) if len(values) else None,ci95=ci,unit='paired within image, stratified by class and original error group'))
        for i in range(4):
            for baseline in ('full_score',f'top_winner_share_{i}','keep_margin_mean','top_margin_mean'):
                pairs=[(metric_values(r)[f'delta_score_{i}'],metric_values(r)[baseline]) for r in local]
                pairs=[(a,b) for a,b in pairs if a is not None and b is not None]
                rho=None
                if len(pairs)>2:
                    a,b=np.asarray(pairs).T
                    if np.ptp(a)>0 and np.ptp(b)>0:
                        v=spearmanr(a,b).statistic
                        if np.isfinite(v):rho=float(v)
                correlations.append(dict(dataset=ds,class_name=cl,source=i,baseline=baseline,n=len(pairs),spearman=rho))
    # Group means use each image once; patch counts are disclosed separately.
    for ds,cl in index:
        for grp in ('TP','FN'):
            for bin_name in ('zero','partial','majority'):
                for source in range(4):
                    per_method={}
                    for method in ('area','nearest'):
                        sub=[r for r in patch if (r['dataset'],r['class_name'],r['error_group'],r['bin'],r['source'],r['projection'])==(ds,cl,grp,bin_name,source,method)]
                        for field in ('source_share_within_bin','bin_share_within_source','signed_score_delta_component','full_top_source_count','new_top_count'):
                            values=[r[field] for r in sub if r[field] is not None]
                            patch_groups.append(dict(dataset=ds,class_name=cl,error_group=grp,occupancy_bin=bin_name,source=source,projection=method,metric=field,**distribution(values)))
                        per_method[method]={r['image']:r for r in sub}
                    common=sorted(set(per_method['area'])&set(per_method['nearest']))
                    for field in ('source_share_within_bin','bin_share_within_source','signed_score_delta_component','full_top_source_count','new_top_count'):
                        diffs=[per_method['area'][im][field]-per_method['nearest'][im][field] for im in common if per_method['area'][im][field] is not None and per_method['nearest'][im][field] is not None]
                        projection_sensitivity.append(dict(dataset=ds,class_name=cl,error_group=grp,occupancy_bin=bin_name,source=source,metric=field,**distribution(diffs)))
    check();write_csv(out/'source_attribution_patch_group_summary.csv',patch_groups);write_csv(out/'projection_sensitivity.csv',projection_sensitivity);write_csv(out/'normal_control.csv',normal)
    dump(out/'source_attribution_image_summary.json',image);write_csv(out/'source_attribution_error_groups.csv',groups);write_csv(out/'source_attribution_patch_summary.csv',patch)
    (out/'source_attribution_casebook').mkdir();dump(out/'source_attribution_casebook'/'all_exchange_cases.json',cases);dump(out/'bootstrap.json',boot);dump(out/'correlations.json',correlations)
    check()
    files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()};dump(out/'source_attribution_audit.json',dict(status='ANALYSIS_COMPLETE_REQUIRES_REVIEW',input_seal_sha256=sha(run/'seal.json'),execution_contract_sha256=sha(execution_contract),files=files,images=len(image),test=sum(r['role']=='test' for r in image),calibration=sum(r['role']=='calibration' for r in image),case_rows=len(cases),bootstrap_seed=20261109,gt_projection=['area','nearest'],encoder_calls=0,gpu_calls=0,rgb_decodes=0,training_updates=0,elapsed_seconds=time.monotonic()-start))

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--output',required=True);p.add_argument('--execution-contract',required=True);a=p.parse_args();execute(a.run,a.output,a.execution_contract)
if __name__=='__main__':main()
