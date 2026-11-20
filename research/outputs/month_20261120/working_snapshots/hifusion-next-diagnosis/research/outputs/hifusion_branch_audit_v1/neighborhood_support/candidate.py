"""Use frozen RGB foreground support in query and matched-normal responses."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
import argparse,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
NEW=('MaskedReference','QueryOnly')
ARMS=('AnomalyDINO_controlled','HiFusion','ShadowMargin',*NEW)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
 return h.hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
def need(x,msg):
 if not x:raise ValueError(msg)
def load_module(path,name,digest):
 need(sha(path)==digest,'module hash '+str(path));sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def guard(a,p,start):
 need(time.monotonic()-start<p[a.mode+'_seconds_cap'],'wall cap')
 need(sum(f.stat().st_size for f in a.output.rglob('*') if f.is_file())<p['output_bytes_cap'],'bytes cap')
def pin(path,digest):need(sha(path)==digest,'input hash '+str(path))
class NormalFitInvalid(Exception):pass

def fit(values,stage):
 need(stage in ('pooled','semantic','area','joint'),'enumerated normal fit stage')
 x=np.asarray(values,float);need(not np.isinf(x).any(),'unexpected infinite normal fit');x=x[np.isfinite(x)]
 if len(x)<25:raise NormalFitInvalid(stage+'_count_below25')
 lo,med,hi=np.quantile(x,[.25,.5,.75],method='linear');iqr=float(hi-lo)
 if iqr<=1e-6*max(1.,float(np.abs(x).max())):raise NormalFitInvalid(stage+'_IQR_degenerate')
 return dict(n=len(x),median=float(med),iqr=iqr)
def region_peaks(map_,mask,labels,n):
 from scipy.ndimage import maximum
 need(map_.shape==mask.shape==labels.shape and np.isfinite(map_).all(),'map shape/finite');need(labels.min()==0 and labels.max()==n-1,'contiguous labels')
 full=np.asarray(maximum(map_,labels,index=np.arange(n)),float)

 # Require spatial support at the scale of one cell of the 112-grid mask.
 # Only foreground neighbors from the same region contribute to the mean.
 # The center is included. Unsupported centers receive the image minimum.
 total = map_.astype(np.float64).copy()
 support = np.ones(map_.shape, dtype=np.uint8)
 for dy, dx in ((0,4),(0,-4),(4,0),(-4,0)):
  center = (slice(max(0,-dy),map_.shape[0]-max(0,dy)),slice(max(0,-dx),map_.shape[1]-max(0,dx)))
  neighbor = (slice(max(0,dy),map_.shape[0]-max(0,-dy)),slice(max(0,dx),map_.shape[1]-max(0,-dx)))
  valid = mask[neighbor] & (labels[center] == labels[neighbor])
  total[center] += np.where(valid,map_[neighbor],0.)
  support[center] += valid
 supported = np.where(support > 1,np.minimum(map_,total/support),map_.min())
 masked=np.asarray(maximum(np.where(mask,supported,-np.inf),labels,index=np.arange(n)),float)
 counts=np.bincount(labels.ravel(),weights=mask.ravel(),minlength=n).astype('int32')
 masked[counts==0]=np.nan
 need(np.isfinite(full).all() and np.all(masked[np.isfinite(masked)]<=full[np.isfinite(masked)]+1e-12),'masked peak upper bound')
 return full,masked,counts

def conditional(query,targets,fg_targets,matches,floor,eligible):
 need(targets.shape==fg_targets.shape and targets.shape[0]==50,'target axes')
 idx=np.maximum(matches,0);available=(matches>=0)&np.isfinite(fg_targets[np.arange(50)[None,:],idx])
 vals=targets[np.arange(50)[None,:],idx];need(np.isfinite(vals[available]).all(),'available target finite')
 counts=available.sum(1);good=eligible&np.isfinite(query)&(counts>=25)
 z=np.full(len(query),np.nan)
 if good.any():
  vv=np.where(available[good],vals[good],np.nan);lo,med,hi=np.nanquantile(vv,[.25,.5,.75],axis=1,method='linear')
  z[good]=(query[good]-med)/np.maximum(hi-lo,floor)
 need(np.isfinite(z[good]).all(),'conditional finite')
 return z,counts

def maxima(values,offsets):
 out=[];ids=[]
 for lo,hi in zip(offsets[:-1],offsets[1:]):
  x=values[lo:hi]
  if not np.isfinite(x).any():out.append(np.nan);ids.append(-1)
  else:
   j=int(np.argmax(np.where(np.isfinite(x),x,-np.inf)));out.append(float(x[j]));ids.append(j)
 return np.array(out),ids

def build_arm(masked,whole,counts,eligible,offsets,matches,h,hp,th,arm):
 need(arm in NEW,'arm');need(np.isfinite(whole).all() and np.isfinite(h).all() and not np.isinf(masked).any() and np.isfinite(hp['iqr']) and hp['iqr']>0,'finite input scores');need(np.array_equal(np.isfinite(masked),counts>0),'masked support finite');n=len(offsets)-1;maxr=int(np.diff(offsets[:51]).max())
 target=np.full((50,maxr),np.nan);ftarget=target.copy();donor=masked if arm=='MaskedReference' else whole
 for j in range(50):
  lo,hi=offsets[j:j+2];target[j,:hi-lo]=donor[lo:hi];ftarget[j,:hi-lo]=masked[lo:hi]
 qeligible=eligible&(counts>0);params={};zout={};donor_counts={};reason=None
 try:
  params['pooled']=fit(donor[:offsets[50]][qeligible[:offsets[50]]],'pooled');floor=params['pooled']['iqr']
  raw={};winners={};standard={}
  for key in ('semantic','area'):
   z,dc=conditional(masked,target,ftarget,matches[key],floor,qeligible);zout[key]=z;donor_counts[key]=dc
   raw[key],winners[key]=maxima(z,offsets);params[key]=fit(raw[key][:50],key)
   standard[key]=(z-params[key]['median'])/params[key]['iqr']
  valid_sem=np.isfinite(raw['semantic']);valid_area=np.isfinite(raw['area']);hn=(h-hp['median'])/hp['iqr']
  rr=(raw['semantic']-params['semantic']['median'])/params['semantic']['iqr'];aa=(raw['area']-params['area']['median'])/params['area']['iqr']
  joint=np.minimum(standard['semantic'],standard['area']);q,qids=maxima(joint,offsets);params['joint']=fit(q[:50],'joint')
  r=np.where(valid_sem,rr,hn);area=np.where(valid_area,aa,hn);d=np.minimum(r,area)
  tr=float(np.sort(np.maximum(hn,r)[50:100])[48]);pool=(h[50:100]<=th)&valid_sem[50:100]&valid_area[50:100]
  if not pool.any():raise NormalFitInvalid('normal_cal_pool_empty')
  td=float(np.max(d[50:100][pool]));valid=valid_sem&valid_area&np.isfinite(q)
  need(np.all(q[valid]<=d[valid]+1e-10) and np.all(~(q>td)|(d>td)),'same-region gate upper bound')
  rlo,rhi=np.quantile(r[:50][valid_sem[:50]],[.25,.75],method='linear');sr=max(float(rhi-rlo),1e-6)
  sq=params['joint']['iqr'];score=np.maximum((h-th)/hp['iqr'],np.where(valid,np.minimum((r-tr)/sr,(q-td)/sq),-np.inf))
  boolean=(h>th)|(valid_sem&valid_area&(r>tr)&(d>td)&(q>td))
  need(np.isfinite(score).all() and np.array_equal(score>0,boolean),'continuous Boolean equivalence')
  need(not np.any((score[50:100]>0)&(h[50:100]<=th)),'normalcal zero added alarms')
  chosen=[]
  for i,j in enumerate(qids):
   rid=int(offsets[i]+j) if j>=0 else -1
   chosen.append(dict(region=j,foreground_pixels=int(counts[rid]) if rid>=0 else 0,semantic_donors=int(donor_counts['semantic'][rid]) if rid>=0 else 0,area_donors=int(donor_counts['area'][rid]) if rid>=0 else 0))
  result=dict(status='ACTIVE',parameters=params,thresholds=dict(HF=th,regional=tr,dual=td),scales=dict(HF=hp['iqr'],regional=sr,joint=sq),cal_pool_size=int(pool.sum()),scores=score.tolist(),r=r.tolist(),q=[None if not np.isfinite(v) else float(v) for v in q],valid=valid.tolist(),winners=chosen,valid_images=int(valid.sum()),normal_fit_valid_images=int(valid[:50].sum()))
 except NormalFitInvalid as exc:
  reason=str(exc);score=(h-th)/hp['iqr'];result=dict(status='HF_ONLY_NORMAL_VALIDITY_FALLBACK',reason=reason,parameters=params,scores=score.tolist(),winners=[dict(region=-1,foreground_pixels=0,semantic_donors=0,area_donors=0) for _ in range(n)],valid=[False]*n,valid_images=0,normal_fit_valid_images=0)
 for key in ('semantic','area'):
  if key not in zout:zout[key]=np.full(len(masked),np.nan)
  if key not in donor_counts:donor_counts[key]=np.zeros(len(masked),int)
 return result,zout,donor_counts

def extract(a,p):
 start=time.monotonic();(a.output/'regions').mkdir();pin(a.regions/'score_seal.json',p['region_seal_sha256']);seal=read(a.regions/'score_seal.json')
 pin(a.foreground/'receipt.json',p['foreground_receipt_sha256']);fgseal=read(a.foreground/'receipt.json')
 for f,h in p['loo_pins'].items():pin(a.loo/f,h)
 ns=read(a.loo/'native/native_seal.json');rs=read(a.loo/'results/receipt.json');renderer=load_module(a.regions.parent/'hifusion_region_evaluate.py','frozen_renderer',p['renderer_sha256'])
 records=[];maps=0;max_parity=0.;input_pins={};class_summary=[]
 for c in p['classes']:
  guard(a,p,start)
  def checked(path,digest):pin(path,digest);input_pins[str(path)]=digest
  for ext in ['.json','.npz']:
   checked(a.regions/'regions'/(c+ext),seal['files']['regions/'+c+ext]);checked(a.loo/'native'/(c+ext),ns['files'][c+ext]);checked(a.foreground/'masks'/(c+ext),fgseal['files']['masks/'+c+ext])
  meta=read(a.regions/'regions'/(c+'.json'));nm=read(a.loo/'native'/(c+'.json'));mm=read(a.foreground/'masks'/(c+'.json'));images=meta['images'];need(images==nm['images']==mm['images'],'native/region/mask IDs')
  with np.load(a.regions/'regions'/(c+'.npz')) as z:
   labels,offsets,areas,keep=[z[k] for k in ['labels','offsets','areas','keep_fraction']];oldmax=z['region_max'];matches={k:z['match_'+k] for k in ['semantic','area']}
  with np.load(a.foreground/'masks'/(c+'.npz')) as z:fg=np.unpackbits(z['shadow'],axis=1,count=112*112).reshape(-1,112,112).astype(bool)
  with np.load(a.loo/'native'/(c+'.npz')) as z:distances,keeps,sizes=[z[k] for k in ['distances','keep','sizes_wh']]
  need(meta['seed_order']==p['seeds'] and meta['fit_images']==images[:50] and len(images)==len(set(images)),'fit/seed identity')
  n=len(images);all_count=np.zeros(len(areas),'int32');masked=np.full(oldmax.shape,np.nan);region_arrays={};classrows=[]
  for key,m in matches.items():
   need(m.shape==(len(areas),50) and np.all(m>=-1),'match axes');need(np.all((m<np.diff(offsets[:51])[None,:])|(m==-1)),'match bounds')
   for j in range(50):need(np.all(m[offsets[j]:offsets[j+1],j]==-1),'fit source LOIO')
  for si,seed in enumerate(p['seeds']):
   name=f'{c}_s{seed}_scores.json';checked(a.regions/name,seal['files'][name]);checked(a.loo/'results'/name,rs['files'][name]);old=read(a.regions/name);lo=read(a.loo/'results'/name)
   need(old['images']==lo['images']==images and old['groups']==['normal_fit']*50+['normal_threshold']*50+['test']*(n-100),'roles')
   refs=[nm['reference_images'].index(x) for x in nm['references'][str(seed)]];h=np.array(old['arms']['HiFusion']['scores']);hp=old['parameters']['hf_z'];th=old['arms']['HiFusion']['threshold']
   for j in range(n):
    if j%25==0:guard(a,p,start)
    map_=renderer.render_hf(distances[j,refs].min(axis=0),keeps[j],sizes[j],lo['parameters']['Baseline']['scales']);mask=np.repeat(np.repeat(fg[j],4,0),4,1);l,u=offsets[j:j+2]
    full,mx,ct=region_peaks(map_,mask,labels[j],u-l);err=float(np.max(np.abs(full-oldmax[si,l:u])));max_parity=max(max_parity,err);need(err<=1e-6,'all-region old HF parity')
    masked[si,l:u]=mx
    if si==0:all_count[l:u]=ct
    else:need(np.array_equal(all_count[l:u],ct),'seed-independent mask coverage')
    maps+=1
   arms={}
   for arm in NEW:
    rec,zz,dc=build_arm(masked[si],oldmax[si],all_count,keep>=.5,offsets,matches,h,hp,th,arm);arms[arm]=rec
    for key in ('semantic','area'):
     region_arrays.setdefault(arm+'_'+key,[]).append(zz[key]);region_arrays.setdefault(arm+'_'+key+'_donors',[]).append(dc[key])
   classrows.append(dict(class_name=c,seed=seed,images=images,groups=old['groups'],old_HF_scores=h.tolist(),old_HF_threshold=th,arms=arms))
  arr={k:np.stack(v) for k,v in region_arrays.items()};arr.update(masked_peak=masked,foreground_count=all_count,offsets=offsets)
  np.savez_compressed(a.output/'regions'/(c+'.npz'),**arr);save(a.output/'regions'/(c+'.json'),dict(images=images,seed_order=p['seeds'],region_counts=np.diff(offsets).tolist()))
  records.extend(classrows);info=dict(class_name=c,maps=maps,regions=len(areas),eligible_old=int((keep>=.5).sum()),eligible_foreground=int(((keep>=.5)&(all_count>0)).sum()),foreground_pixels_total=int(all_count.sum()),seconds=time.monotonic()-start,statuses={str(x['seed']):{a:x['arms'][a]['status'] for a in NEW} for x in classrows});class_summary.append(info);print(json.dumps(info),flush=True)
 need(maps==10086 and len(records)==36,'full extraction');save(a.output/'features.json',records);save(a.output/'class_summary.json',class_summary);guard(a,p,start)
 save(a.output/'receipt.json',dict(status='SEALED_BEFORE_LABEL_EVALUATION',source_sha256=sha(__file__),protocol_sha256=sha(a.protocol),input_pins=input_pins,files={str(f.relative_to(a.output)):sha(f) for f in a.output.rglob('*') if f.is_file()},HF_maps_rebuilt=maps,max_old_region_peak_error=max_parity,encoder_calls=0,GT_decodes=0,test_labels_read=False,elapsed_seconds=time.monotonic()-start))

def local_inputs(a,p):
 for name,h in p['local_input_pins'].items():pin(a.root/name,h)
 receipt=read(a.features/'receipt.json');need(receipt['status']=='SEALED_BEFORE_LABEL_EVALUATION' and receipt['source_sha256']==sha(__file__) and receipt['protocol_sha256']==sha(a.protocol),'feature seal')
 for f,h in receipt['files'].items():pin(a.features/f,h)
 return receipt

def score(a,p):
 start=time.monotonic();receipt=local_inputs(a,p);old={(x['class_name'],x['seed']):x for x in read(a.root/'continuous_score/production/scores.json')};out=[]
 for f in read(a.features/'features.json'):
  guard(a,p,start);b=old[f['class_name'],f['seed']];need(b['images']==f['images'] and b['groups']==f['groups'],'score identities')
  need(b['arms']['HiFusion']['scores']==f['old_HF_scores'] and b['arms']['HiFusion']['threshold']==f['old_HF_threshold'],'frozen HF exact parity')
  arms={a:b['arms'][a] for a in ['AnomalyDINO_controlled','HiFusion','ShadowMargin']}
  arms.update({a:dict(scores=f['arms'][a]['scores'],threshold=0.) for a in NEW});out.append(dict(class_name=f['class_name'],seed=f['seed'],images=f['images'],groups=f['groups'],arms=arms))
 need(len(out)==36,'score cells');save(a.output/'scores.json',out);guard(a,p,start)
 save(a.output/'receipt.json',dict(status='SEALED_BEFORE_LABEL_EVALUATION',source_sha256=sha(__file__),protocol_sha256=sha(a.protocol),feature_receipt_sha256=sha(a.features/'receipt.json'),files={'scores.json':sha(a.output/'scores.json')},test_labels_read=False,elapsed_seconds=time.monotonic()-start))

def summary(cells):
 out={}
 for arm in ARMS:
  row={}
  for k,path in [('auroc',('auroc',)),('image_ap',('image_ap',)),('cal_recall',('cal','recall')),('cal_fpr',('cal','fpr')),('roc_recall',('roc','recall')),('roc_fpr',('roc','fpr'))]:
   sv={}
   for s in (17,29,43):
    vv=[]
    for c in cells:
     if c['seed']!=s:continue
     v=c['arms'][arm]
     for part in path:v=v[part]
     vv.append(v)
    sv[str(s)]=float(np.mean(vv))
   row[k]=dict(mean=float(np.mean(list(sv.values()))),seed_sample_sd=float(np.std(list(sv.values()),ddof=1)),seed_values=sv)
  row['totals']={mode:{k:sum(c['arms'][arm][mode][k] for c in cells) for k in ['TP','FN','FP','TN','rescued','lost','new_fp','removed_fp']} for mode in ['cal','roc']};out[arm]=row
 return out

def evaluate(a,p):
 start=time.monotonic();local_inputs(a,p);sr=read(a.scores/'receipt.json');need(sr['protocol_sha256']==sha(a.protocol) and sr['feature_receipt_sha256']==sha(a.features/'receipt.json'),'score receipt chain')
 for f,h in sr['files'].items():pin(a.scores/f,h)
 helper=load_module(a.helper,'continuous_metrics',p['metric_helper_sha256']);prior=read(a.root/'continuous_score/evaluation/per_image.json');pm={(x['image'],x['seed']):x for x in prior};cells=[];events=[]
 for d in read(a.scores/'scores.json'):
  guard(a,p,start);ims=d['images'][100:];rows=[pm[x,d['seed']] for x in ims];y=np.array([x['label'] for x in rows],bool);ss={a:np.array(v['scores'][100:]) for a,v in d['arms'].items()};ct={a:v['threshold'] for a,v in d['arms'].items()};rt={a:helper.roc_threshold(y,v) for a,v in ss.items()};metrics={}
  for arm in ARMS:
   v=helper.rankings(y,ss[arm]);v['cal']=helper.operating(y,ss[arm],ct[arm],ss['HiFusion']>ct['HiFusion']);v['roc']=helper.operating(y,ss[arm],rt[arm],ss['HiFusion']>rt['HiFusion'])
   v['paired_vs_previous']={mode:helper.operating(y,ss[arm],tau[arm],ss['ShadowMargin']>tau['ShadowMargin']) for mode,tau in [('cal',ct),('roc',rt)]}
   v['paired_vs_AD']={mode:helper.operating(y,ss[arm],tau[arm],ss['AnomalyDINO_controlled']>tau['AnomalyDINO_controlled']) for mode,tau in [('cal',ct),('roc',rt)]}
   need(v['roc']['fpr']<=.05+1e-12,'ROC cap');metrics[arm]=v
   if arm in NEW:need(v['cal']['lost']==0 and v['cal']['removed_fp']==0,'old HF alarms preserved')
  for i,im in enumerate(ims):
   row=dict(image=im,class_name=d['class_name'],seed=d['seed'],label=int(y[i]),scores={a:float(v[i]) for a,v in ss.items()},cal={a:bool(v[i]>ct[a]) for a,v in ss.items()},roc={a:bool(v[i]>rt[a]) for a,v in ss.items()})
   for mode in ['cal','roc']:
    for arm in ['AnomalyDINO_controlled','HiFusion','ShadowMargin']:need(row[mode][arm]==rows[i][mode][arm],'unchanged comparator decision')
   events.append(row)
  cells.append(dict(class_name=d['class_name'],seed=d['seed'],arms=metrics))
 need(len(events)==6486 and len(cells)==36,'full metrics');s=summary(cells);acceptance={}
 for arm in NEW:
  ds={seed:s[arm]['auroc']['seed_values'][seed]-s['ShadowMargin']['auroc']['seed_values'][seed] for seed in ['17','29','43']}
  acceptance[arm]=dict(auroc_delta_by_seed=ds,mean_auroc_delta=s[arm]['auroc']['mean']-s['ShadowMargin']['auroc']['mean'],all_seed_auroc_improved=all(x>0 for x in ds.values()),roc_recall_delta=s[arm]['roc_recall']['mean']-s['ShadowMargin']['roc_recall']['mean'],cal_FP_not_increased_vs_previous=s[arm]['totals']['cal']['FP']<=s['ShadowMargin']['totals']['cal']['FP'],cal_TP_not_reduced_vs_previous=s[arm]['totals']['cal']['TP']>=s['ShadowMargin']['totals']['cal']['TP'])
  v=acceptance[arm];v['same_actual_ROC_FP_per_cell']=all(c['arms'][arm]['roc']['FP']==c['arms']['ShadowMargin']['roc']['FP'] for c in cells);v['further_improvement_gate']=v['same_actual_ROC_FP_per_cell'] and v['all_seed_auroc_improved'] and v['roc_recall_delta']>=0 and v['cal_FP_not_increased_vs_previous'] and v['cal_TP_not_reduced_vs_previous']
 result=dict(status='COMPLETE_REVIEW_REQUIRED',summary=s,original6=summary([x for x in cells if x['class_name'] in p['classes'][:6]]),added6=summary([x for x in cells if x['class_name'] in p['classes'][6:]]),per_class={c:summary([x for x in cells if x['class_name']==c]) for c in p['classes']},cells=cells,acceptance=acceptance,limitations=p['limitations']);save(a.output/'results.json',result);save(a.output/'per_image.json',events);guard(a,p,start)
 save(a.output/'receipt.json',dict(status='COMPLETE_REVIEW_REQUIRED',source_sha256=sha(__file__),protocol_sha256=sha(a.protocol),score_receipt_sha256=sha(a.scores/'receipt.json'),files={f.name:sha(f) for f in a.output.iterdir()},elapsed_seconds=time.monotonic()-start))
 print(json.dumps(dict(summary={a:{k:s[a][k]['mean'] for k in ['auroc','image_ap','cal_recall','cal_fpr','roc_recall','roc_fpr']} for a in ARMS},acceptance=acceptance)))

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=['extract','score','evaluate'])
 for k in ['protocol','output']:ap.add_argument('--'+k,type=Path,required=True)
 for k in ['regions','foreground','loo','root','features','scores','helper']:ap.add_argument('--'+k,type=Path)
 a=ap.parse_args();p=read(a.protocol);need(sha(__file__)==p['source_sha256'],'source hash');need(not a.output.exists(),'refuse overwrite');a.output.mkdir(parents=True)
 try:globals()[a.mode](a,p)
 except Exception as exc:save(a.output/'failure.json',dict(error=repr(exc)));raise
if __name__=='__main__':main()
