"""Read-only MVTec cache replay. Never imports a model or writes frozen caches."""
import argparse,concurrent.futures,hashlib,json,os,time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import label

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def flip(a,b):
 a=np.asarray(a,bool);b=np.asarray(b,bool);return dict(old=int(a.sum()),new=int(b.sum()),gain=int((~a&b).sum()),loss=int((a&~b).sum()),net=int(b.sum()-a.sum()))
def worker(job):
 root,out,cls,configs,expected=job;root=Path(root);out=Path(out);run=root/'runs/course_p1p2_mvtec_ad_v1';data=root/'data/mvtec_ad/raw';gtcache={};summaries={};internal={}
 for cfg in configs:
  cp=root/'research/outputs/course_p1p2_mvtec_ad_v1/metrics'/cfg/(cls+'.json');compact=read(cp);dp=root/compact['detail_path'];assert sha(dp)==compact['detail_sha256']==expected[cfg][cls]['detail_sha256'];d=read(dp);assert d['metrics']==compact['metrics'];inputs=d['inputs']['inputs'];cal=[x for x in inputs if x['role']=='calibration'];test=[x for x in inputs if x['role']=='test'];assert len(cal)==20
  folder=run/'predictions'/cfg/cls;maps_read=0;bytes_read=0
  def load(x):
   nonlocal maps_read,bytes_read
   p=folder/(hashlib.sha256(x['image'].encode()).hexdigest()[:20]+'.npz');mp=p.with_suffix('.json');assert sha(mp)==x['meta_sha256'];meta=read(mp);assert meta['map_sha256']==x['map_sha256'] and sha(p)==x['map_sha256'];assert meta['image']==x['image'] and meta['role']==x['role'] and meta['configuration']==cfg and meta['class_name']==cls
   with np.load(p,allow_pickle=False) as z:a=z['map'].copy()
   assert a.shape==(448,448) and np.isfinite(a).all() and np.isfinite(meta['score']);maps_read+=1;bytes_read+=p.stat().st_size;return a,meta
  cv=[];refsets=[]
  for x in cal:
   a,meta=load(x);cv.append([meta['score'],float(a.max())]);refsets.append(meta.get('extra',{}).get('reference_ids'))
  cv=np.array(cv);tt=np.vstack([cv.max(axis=0)]+[np.delete(cv,j,axis=0).max(axis=0) for j in range(20)])
  assert np.array_equal(tt[0],[d['metrics']['threshold'],d['metrics']['map_threshold']]),(cfg,cls,tt[0],d['metrics'])
  unique,inverse=np.unique(tt,axis=0,return_inverse=True);cost=[dict(normal_images=0,pixels=0,positive_pixels=0,gated_positive_pixels=0,map_positive_images=0,head_alarms=0) for _ in unique]
  scores=[];labels=[];region_image=[];critical=[];region_ids=[];nominal_records={(x['image'],x['original_component_id']):x for x in d['original_components']};preds={x['image']:x for x in d['predictions']}
  for i,x in enumerate(test):
   a,meta=load(x);score=meta['score'];scores.append(score);labels.append(x['label']);assert score==preds[x['image']]['score']
   if not x['label']:
    for t,z in zip(unique,cost):
     positives=int((a>t[1]).sum());alert=score>t[0];z['normal_images']+=1;z['pixels']+=a.size;z['positive_pixels']+=positives;z['gated_positive_pixels']+=positives*int(alert);z['map_positive_images']+=int(positives>0);z['head_alarms']+=int(alert)
    assert int((a>tt[0,1]).sum())/a.size==preds[x['image']]['thresholded_pixel_fraction']
    continue
   maskpath=data/x['mask']
   if x['mask'] not in gtcache:
    h=sha(maskpath);assert h==x['mask_sha256'];cc,n=label(np.asarray(Image.open(maskpath).convert('L'))>0,np.ones((3,3)));gtcache[x['mask']]=(h,cc,n)
   h,cc,n=gtcache[x['mask']];assert h==x['mask_sha256'];up=cv2.resize(a,(cc.shape[1],cc.shape[0]),interpolation=cv2.INTER_LINEAR)
   for rid in range(1,n+1):
    values=up[cc==rid];v=[float(values.max()),float(np.partition(values,(len(values)-1)//2)[(len(values)-1)//2])];prior=nominal_records[(x['image'],rid)];assert len(values)==prior['original_area'];assert (v[0]>tt[0,1])==(prior['coverage']>0) and (v[1]>tt[0,1])==(prior['coverage']>.5)
    critical.append(v);region_image.append(i);region_ids.append([x['image'],rid,len(values)])
  scores=np.array(scores);labels=np.array(labels,bool);critical=np.array(critical);ri=np.array(region_image);assert len(critical)==len(d['original_components'])
  assert int((scores[~labels]>tt[0,0]).sum())==d['metrics']['false_positive_images'];assert int((scores[labels]>tt[0,0]).sum())==d['metrics']['true_positive_images']
  for z in cost:z['pixel_fpr']=z['positive_pixels']/z['pixels'];z['gated_pixel_fpr']=z['gated_positive_pixels']/z['pixels']
  summaries[cfg]=dict(class_name=cls,calibration_images=[x['image'] for x in cal],calibration_values=cv.tolist(),thresholds=tt.tolist(),normal_costs=[cost[j] for j in inverse],normal_n=int((~labels).sum()),anomaly_n=int(labels.sum()),regions=len(critical),detail_sha256=sha(dp),compact_sha256=sha(cp),input_signature_sha256=d['input_signature_sha256'],maps_verified=maps_read,compressed_bytes_verified=bytes_read,reference_ids=refsets[0],all_calibration_reference_ids_equal=all(r==refsets[0] for r in refsets))
  internal[cfg]=dict(scores=scores,labels=labels,critical=critical,ri=ri,thresholds=tt,region_ids=region_ids,test_images=[x['image'] for x in test])
 print('CLASS_VERIFIED',cls,len(configs),flush=True)
 np.savez_compressed(out/(cls+'_statistics.npz'),**{cfg+'__'+key:value for cfg,v in internal.items() for key,value in v.items() if key not in ['region_ids','test_images']})
 return cls,summaries,internal

def main(a):
 start=time.monotonic();out=a.output;out.mkdir(parents=True,exist_ok=True);assert not (out/'result.json').exists();p=read(a.protocol);prior=read(a.prior);expected={c:{} for c in p['configurations']}
 for x in prior['inputs']:expected[x['configuration']][x['class_name']]=x
 write(out/'launch.json',dict(time=time.time(),source_sha256=sha(__file__),protocol_sha256=sha(a.protocol),prior_sha256=sha(a.prior),new_forwards=0,training_steps=0,source_root=p['read_only_root']))
 jobs=[(p['read_only_root'],str(out),c,p['configurations'],expected) for c in p['classes']];data={};rows={}
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  for cls,s,v in pool.map(worker,jobs):rows[cls]=s;data[cls]=v
 results=[]
 for old,new in p['pairs']:
  classes=[]
  for c in p['classes']:
   a1,b=[data[c][cfg] for cfg in [old,new]];sa,sb=[rows[c][cfg] for cfg in [old,new]];assert sa['calibration_images']==sb['calibration_images'];assert a1['test_images']==b['test_images'] and a1['region_ids']==b['region_ids'] and np.array_equal(a1['labels'],b['labels']);loo=[];persistent_gain={};persistent_loss={}
   for j in range(21):
    bits=[];heads=[]
    for v in [a1,b]:
     head=v['scores']>v['thresholds'][j,0];hit=v['critical']>v['thresholds'][j,1];bits.append(dict(always_any=hit[:,0],always_half=hit[:,1],gated_any=hit[:,0]&head[v['ri']],gated_half=hit[:,1]&head[v['ri']]));heads.append(head)
    transitions={name:flip(bits[0][name],bits[1][name]) for name in bits[0]};y=a1['labels'];item=dict(omitted=None if j==0 else sa['calibration_images'][j-1],regions=transitions,normal=flip(heads[0][~y],heads[1][~y]),anomaly=flip(heads[0][y],heads[1][y]))
    for name in transitions:
     g=~bits[0][name]&bits[1][name];l=bits[0][name]&~bits[1][name]
     if j==0:persistent_gain[name]=g.copy();persistent_loss[name]=l.copy()
     else:persistent_gain[name]&=g;persistent_loss[name]&=l
    if j==0:nominal=item
    else:loo.append(item)
   classes.append(dict(class_name=c,nominal=nominal,loo=loo,persistent_gains={k:int(v.sum()) for k,v in persistent_gain.items()},persistent_losses={k:int(v.sum()) for k,v in persistent_loss.items()}))
  aggregate={}
  for name in ['always_any','always_half','gated_any','gated_half']:
   net=sum(r['nominal']['regions'][name]['net'] for r in classes)
   aggregate[name]=dict(nominal={k:sum(r['nominal']['regions'][name][k] for r in classes) for k in ['gain','loss','net']},persistent_gain=sum(r['persistent_gains'][name] for r in classes),persistent_loss=sum(r['persistent_losses'][name] for r in classes),single_omission_min=min(net-r['nominal']['regions'][name]['net']+min(x['regions'][name]['net'] for x in r['loo']) for r in classes),single_omission_max=max(net-r['nominal']['regions'][name]['net']+max(x['regions'][name]['net'] for x in r['loo']) for r in classes),class_sign_reversals=[r['class_name'] for r in classes if any(x['regions'][name]['net']*r['nominal']['regions'][name]['net']<0 for x in r['loo'])])
  results.append(dict(old=old,new=new,classes=classes,aggregate=aggregate))
 write(out/'result.json',dict(status='COMPLETE_READ_ONLY_CACHE_REPLAY',source_sha256=sha(__file__),protocol_sha256=sha(a.protocol),configurations=rows,pairs=results,maps_verified=sum(v['maps_verified'] for rr in rows.values() for v in rr.values()),seconds=time.monotonic()-start,new_forwards=0,training_steps=0))
 print('COMPLETE',time.monotonic()-start,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
