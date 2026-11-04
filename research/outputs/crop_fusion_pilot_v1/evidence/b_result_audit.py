"""Independent B read-only audit. No imports from candidate implementation, no model."""
from pathlib import Path
import json, hashlib, time, sys
import numpy as np, cv2
from scipy.ndimage import gaussian_filter
import tifffile
start=time.monotonic();out=Path(sys.argv[1]);src=Path(sys.argv[2]);report=Path(sys.argv[3]);checks=0;maxerr=0.
def rd(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def ck(ok,where):
 global checks
 assert bool(ok),where
 checks+=1
def close(a,b,tol=1e-12):
 global maxerr
 e=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));maxerr=max(e,maxerr);ck(e<=tol,('numeric',e,tol))
def top(a):
 a=np.asarray(a).ravel();n=max(1,int(a.size*.01));return float(np.sort(a)[-n:].mean())
c=rd(out/'contract.json');m=rd(src/'research/course/crop_fusion_v2/selection_manifest.json');p=rd(src/'research/course/crop_fusion_v2/protocol.json');source=rd(out/'source_receipt.json')
ck(sha(out/'contract.json')==source['contract_sha256'],'contract hash')
ck(sha(src/'research/course/crop_fusion_v2/selection_manifest.json')==c['parent_manifest_sha256'],'manifest hash')
for path,h in source['files'].items():ck(sha(src/path)==h,('executed source',path))
qualification_root=out;carry_extra=0
if source.get('execution_amendment_sha256'):
 amendment=rd(out/'execution_amendment.json');ck(sha(out/'execution_amendment.json')==source['execution_amendment_sha256'],'amendment signed');qualification_root=Path(amendment['prior_output'])
 for name,h in amendment['prior_receipts'].items():ck(sha(qualification_root/name)==h,'prior receipt hash')
 interruption=rd(qualification_root/'interruption_receipt.json');ck(interruption['test_maps']==0 and not interruption['invalid'],'normal-only interruption');carry_extra=interruption['forward_upper_bound']-2376-28-len(interruption['valid_feature_files']);ck(carry_extra==1,'conservative in-flight allowance')
 for name,h in interruption['valid_feature_files'].items():ck((out/'features'/name).is_symlink() and sha(out/'features'/name)==h,'signed resumed feature')
 for name in ['official_qualification.json','cache_qualification.json']:ck(sha(out/name)==amendment['prior_receipts'][name],'imported qualification identity')
q=rd(out/'official_qualification.json');ck(q['status']=='PASS' and q['views']==2376,'qualification PASS/views');ck(len(q['rows'])==108,'qualification rows');seen=set();qmax=0.
for r in q['rows']:
 ds,cl,k,im=r['dataset'],r['class_name'],r['k'],r['image'];spec=m['datasets'][ds]['classes'][cl];qi=spec['calibration'][:2].index(im);seen.add((ds,cl,k,qi));stem=qualification_root/'qualification'/ds/cl/f'k{k}';z=np.load(stem/f'query{qi}_comparison.npz')
 ck(np.array_equal(z['keep'],z['oracle_keep']),'keep exact');close(z['features'],z['oracle_features'],2e-5);close(z['candidate'],z['oracle'],2e-5)
 original=stem/'official/anomaly_maps/seed=0'/cl/'test/good'/Path(im).stem;raw=np.load(str(original)+'.npy');tif=tifffile.imread(str(original)+'.tiff');close(z['oracle'],raw,0)
 expected=gaussian_filter(cv2.resize(z['candidate'],spec['expected_assets'][im]['size_wh'],interpolation=cv2.INTER_LINEAR),4);close(expected,tif,2e-5);close(top(z['candidate']),top(raw),2e-5)
 ck(r['keep_equal'] and max(r['errors'].values())<=2e-5,'reported qualification');qmax=max(qmax,max(r['errors'].values()))
ck(len(seen)==108,'unique qualification')
a=rd(out/'cache_qualification.json');ck(a['status']=='PASS_AUDIT_COMPLETED','cache audit status');ck(len(a['entries'])==2090 and len(a['probes'])==28,'cache counts');ck(len(a['accepted'])==a['accepted_count'],'cache admitted count');ck('grid' in a['rejected_classes'],'grid refused')
old=a['legacy_identity'];oldbody={k:v for k,v in old.items() if k!='identity_sha256'};ck(hashlib.sha256(json.dumps(oldbody,sort_keys=True,separators=(',',':')).encode()).hexdigest()==old['identity_sha256'],'old identity')
probes=rd(src/'research/outputs/crop_fusion_pilot_v1/cache_probe_manifest.json')['probes'];ck({(r['class_name'],r['image'],r['angle']) for r in probes}=={(r['class_name'],r['image'],r['angle']) for r in a['probes']},'probe IDs')
cache=Path('/data/disk1/home/kgliang033/projects/aiaa3201-mvtec-ad-baselines/runs/course_p1p2_mvtec_ad_v1/features/native_ad448')
for e in a['entries']:
 cl=e['image'].split('/')[0];key=e['key'];ck(sha(cache/f'{key}.json')==e['metadata_sha256'],'cache meta');ck(sha(cache/f'{key}.npz')==e['array_sha256'],'cache array')
 should=(cl not in a['rejected_classes'] and e['global_identity'] and e['rgb_equal'] and e['tensor_equal'] and e['valid']);ck((key in a['accepted'])==should,'cache eligibility')
if source.get('execution_amendment_sha256'):
 gq=rd(out/'gpu_qualification.json');ck(gq['status']=='PASS' and len(gq['rows'])==32 and len(gq['map_errors'])==8,'gpu qualification completeness')
 ck({(r['dataset'],r['class_name'],r['mode'],r['crop']) for r in gq['rows']}=={(sc['dataset'],sc['class_name'],mode,vi) for sc in c['scope'] for mode in ['hi','lo'] for vi in range(4)},'all gpu qualification grids')
 sys.path.insert(0,'/data/disk1/home/kgliang033/projects/aiaa3201/third_party/AnomalyDINO')
 from src.backbones import DINOv2Wrapper
 wrapper=DINOv2Wrapper.__new__(DINOv2Wrapper)
 for sc in c['scope']:
  ds,cl,im=sc['dataset'],sc['class_name'],sc['calibration'][0];spec=m['datasets'][ds]['classes'][cl];hw=spec['expected_assets'][im]['size_wh'][::-1]
  key=hashlib.sha256(f'{ds}|{im}|0|whole'.encode()).hexdigest()[:24]
  with np.load(out/'features'/f'{key}.npz') as z:whole=z['features'];grid=tuple(z['grid'])
  np.random.seed(0);keep=wrapper.compute_background_mask(whole,grid,threshold=10,masking_type=spec['official_query_masking']).reshape(grid);keep=cv2.resize(keep.astype(np.uint8),hw[::-1],interpolation=cv2.INTER_NEAREST)
  for mode in ['hi','lo']:
   cpu_map=np.zeros(hw);gpu_map=np.zeros(hw);coverage=np.zeros(hw);ch,cw=round(4*hw[0]/7),round(4*hw[1]/7)
   for vi,(x,y) in enumerate([(0,0),(hw[1]-cw,0),(0,hw[0]-ch),(hw[1]-cw,hw[0]-ch)]):
    row=next(row for row in gq['rows'] if (row['dataset'],row['class_name'],row['mode'],row['crop'])==(ds,cl,mode,vi));ck(row['image']==im and sha(out/row['path'])==row['array_sha256'],'GPU parity input/hash')
    with np.load(out/row['path']) as z:
     close(z['cpu'],z['gpu'],2e-5);close(float(abs(z['cpu']-z['gpu']).max()),row['max_abs']);cpu_map[y:y+ch,x:x+cw]+=cv2.resize(z['cpu'],(cw,ch),interpolation=cv2.INTER_LINEAR);gpu_map[y:y+ch,x:x+cw]+=cv2.resize(z['gpu'],(cw,ch),interpolation=cv2.INTER_LINEAR);coverage[y:y+ch,x:x+cw]+=1
   ck(coverage.min()>0,'GPU parity coverage');cpu_map=gaussian_filter(cpu_map/coverage*keep,4);gpu_map=gaussian_filter(gpu_map/coverage*keep,4);close(cpu_map,gpu_map,2e-5)
   row=next(row for row in gq['map_errors'] if (row['dataset'],row['class_name'],row['mode'])==(ds,cl,mode));close(float(abs(cpu_map-gpu_map).max()),row['map_max']);close(abs(top(cpu_map)-top(gpu_map)),row['score_abs']);ck(row['score_abs']<=2e-5,'GPU parity top1')
seal=rd(out/'score_seal.json');ck(seal['status']=='SEALED_BEFORE_GT_EVALUATION','sealed status')
for path,h in seal['files'].items():ck(sha(out/path)==h,('seal',path))
for path,h in rd(out/'evaluation_seal.json').items():ck(sha(out/path)==h,('evaluation seal',path))
score=rd(out/'scores.json');threshold=rd(out/'thresholds.json');maps=rd(out/'maps.json');evaluation=rd(out/'evaluation.json');imageeval=rd(out/'image_evaluation.json');pairs=rd(out/'paired_changes.json');run=rd(out/'run_receipt.json')
lookup={(r['dataset'],r['image']):r for r in score};expected={(s['dataset'],i) for s in c['scope'] for i in s['test']+s['calibration']};ck(set(lookup)==expected and len(lookup)==len(score),'exact score identities')
ck(len(maps)==379 and {(r['dataset'],r['image']) for r in maps}=={(s['dataset'],i) for s in c['scope'] for i in s['test']},'exact map IDs');ck(len(imageeval)==379*6,'image metric rows')
iel={(r['dataset'],r['image'],r['arm']):r for r in imageeval};summary={(r['dataset'],r['class_name'],r['arm']):r for r in evaluation['summary']};stats={};allpred={};normal=0
for s in c['scope']:
 ds,cl=s['dataset'],s['class_name'];spec=m['datasets'][ds]['classes'][cl];normal+=sum(spec['expected_assets'][im]['label']==0 for im in s['test'])
 for arm in c['arms']:
  vals=sorted(lookup[ds,i]['scores'][arm] for i in s['calibration']);t=.95*vals[18]+.05*vals[19];close(t,threshold[f'{ds}/{cl}'][arm]);t=threshold[f'{ds}/{cl}'][arm];labs=[];pred=[];ss=[]
  for im in s['test']:
   lab=spec['expected_assets'][im]['label'];value=lookup[ds,im]['scores'][arm];pvalue=int(value>t);r=iel[ds,im,arm];ck(r['label']==lab and r['pred']==pvalue,'image labels/pred');close(r['score'],value);close(r['threshold'],t);labs.append(lab);pred.append(pvalue);ss.append(value);allpred[ds,im,arm]=(lab,pvalue)
  labs=np.asarray(labs);pred=np.asarray(pred);ss=np.asarray(ss);pos=ss[labs==1];neg=ss[labs==0];auc=float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)));fp=int(((labs==0)&(pred==1)).sum());fn=int(((labs==1)&(pred==0)).sum());sr=summary[ds,cl,arm];ck(sr['fp']==fp and sr['fn']==fn and sr['normal']==len(neg) and sr['anomaly']==len(pos),'summary counts');close(sr['image_auroc'],auc);stats[ds,cl,arm]=[np.zeros(65536,np.int64),np.zeros(65536,np.int64)]
ck(normal==251,'all selected normal images')
roots={'visa_old':Path('/data/disk1/home/kgliang033/projects/aiaa3201/data/visa_course/raw'),'visa_new':Path('/data/disk1/home/kgliang033/projects/aiaa3201-member-b-baselines/data/visa12/raw'),'mvtec_ad':Path('/data/disk1/home/kgliang033/projects/aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw')}
def data(ds,im):
 if ds=='mvtec_ad':return roots[ds]/im
 x=roots['visa_old']/im;return x if x.exists() else roots['visa_new']/im
assets=rd(out/'assets.json');asset_ids={sc['dataset']+':'+im for sc in c['scope'] for im in sc['reference']+sc['calibration']+sc['test']};ck(set(assets)==asset_ids and len(assets)==475,'exact475 RGB asset identities')
for tag,expected_sha in assets.items():
 ds,im=tag.split(':',1);asset=m['datasets'][ds]['classes'][im.split('/')[0]]['expected_assets'][im];ck(expected_sha==asset['image_sha256'] and sha(data(ds,im))==expected_sha,'input final rehash')
for ni,r in enumerate(maps):
 ds,cl,im=r['dataset'],r['class_name'],r['image'];asset=m['datasets'][ds]['classes'][cl]['expected_assets'][im];ck(sha(out/r['path'])==r['sha256'],'map checksum')
 if asset['label']:
  path=data(ds,asset['mask']);ck(sha(path)==asset['mask_sha256'],'GT checksum');gt=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)>0
 else:
  ck(asset['mask'] is None,'normal mask absent');gt=np.zeros(asset['size_wh'][::-1],bool)
 with np.load(out/r['path']) as z:
  for arm in c['arms']:
   amap=z['AD_official' if arm=='W_map_top1' else arm];row=iel[ds,im,arm];ck(amap.dtype==np.float64 and amap.shape==gt.shape and np.isfinite(amap).all(),'map schema')
   if arm!='AD_official':
    n=max(1,int(amap.size*.01));close(float(np.partition(amap.ravel(),amap.size-n)[-n:].mean()),row['score'])
   y,x=np.unravel_index(np.argmax(amap),amap.shape);ck(row['peak_xy']==[int(x),int(y)] and row['peak_in_gt']==bool(gt[y,x]),'peak support');n=max(1,int(amap.size*.01));selected=np.argpartition(amap.ravel(),amap.size-n)[-n:];close(row['top1_gt_fraction'],float(gt.ravel()[selected].mean()))
   bounds=(0,1) if arm=='Template' else (-.0001,2.0001);hp=np.histogram(amap[gt],bins=65536,range=bounds)[0];hn=np.histogram(amap[~gt],bins=65536,range=bounds)[0];stats[ds,cl,arm][0]+=hp;stats[ds,cl,arm][1]+=hn
 if ni%40==0:print('B_AUDIT_MAP',ni+1,len(maps),flush=True)
for key,(hp,hn) in stats.items():
 sr=summary[key];n0=hn.sum();n1=hp.sum();lower=np.r_[0,np.cumsum(hn)[:-1]];auc=float(np.sum(hp*(lower+.5*hn))/(n0*n1));tp=np.cumsum(hp[::-1]);fp=np.cumsum(hn[::-1]);ap=float(np.sum(hp[::-1]/n1*tp/np.maximum(tp+fp,1)));close(sr['pixel_auroc'],auc);close(sr['pixel_ap'],ap);ck(sr['positive_pixels']==int(n1) and sr['negative_pixels']==int(n0),'pixel counts')
margin_rows=[dict(dataset=r['dataset'],class_name=r['class_name'],image=r['image'],arm=r['arm'],label=r['label'],pred=r['pred'],signed_margin=r['score']-r['threshold'],absolute_margin=abs(r['score']-r['threshold'])) for r in imageeval]
margin_summary=[]
for sc in c['scope']:
 for arm in c['arms']:
  rows=[r for r in margin_rows if r['dataset']==sc['dataset'] and r['class_name']==sc['class_name'] and r['arm']==arm]
  closest=min(rows,key=lambda r:r['absolute_margin'])
  margin_summary.append(dict(dataset=sc['dataset'],class_name=sc['class_name'],arm=arm,min_absolute_margin=closest['absolute_margin'],closest_image=closest['image'],within_2e_minus5=sum(r['absolute_margin']<=2e-5 for r in rows),within_4e_minus5=sum(r['absolute_margin']<=4e-5 for r in rows)))
critical_2e5=[r for r in margin_rows if r['absolute_margin']<=2e-5]
critical_4e5=[r for r in margin_rows if r['absolute_margin']<=4e-5]
expected_pairs={}
for s in c['scope']:
 ds,cl=s['dataset'],s['class_name']
 for im in s['test']:
  lab,pa=allpred[ds,im,'CropFusion_K'];ar=iel[ds,im,'CropFusion_K']
  for comp in ['AD_official','W_map_top1','LoFusion_K']:
   _,pb=allpred[ds,im,comp]
   if pa==pb:continue
   event=('rescued' if pa else 'lost') if lab else ('new_fp' if pa else 'removed_fp');sup='GT_PEAK' if ar['peak_in_gt'] else ('GT_TOP1_ONLY' if ar['top1_gt_fraction']>0 else 'NO_GT_TOP1');expected_pairs[ds,im,comp]=(event,sup)
ck(len(pairs)==len(expected_pairs),'paired count')
for r in pairs:ck(expected_pairs[r['dataset'],r['image'],r['comparator']]==(r['event'],r['support']),'paired changes')
# Independent normalized inner-product retrieval against full whole banks on fixed first normal/anomaly.
import faiss
faiss.omp_set_num_threads(6)
sys.path.insert(0,'/data/disk1/home/kgliang033/projects/aiaa3201/third_party/AnomalyDINO')
from src.backbones import DINOv2Wrapper
wrapper=DINOv2Wrapper.__new__(DINOv2Wrapper)
def features(ds,im,angle=0):
 key=hashlib.sha256(f'{ds}|{im}|{angle}|whole'.encode()).hexdigest()[:24]
 with np.load(out/'features'/f'{key}.npz') as z:return z['features'].copy(),tuple(z['grid'])
def normalize(x):
 # FP64 normalization then float32 is deliberately independent of faiss.normalize_L2.
 y=x.astype(np.float64);return (y/np.linalg.norm(y,axis=1,keepdims=True)).astype(np.float32)
for scope in c['scope']:
 ds,cl=scope['dataset'],scope['class_name'];spec=m['datasets'][ds]['classes'][cl]
 refs=np.concatenate([features(ds,im,a)[0] for im in scope['reference'] for a in range(0,360,45)])
 idx=faiss.IndexFlatIP(384);idx.add(normalize(refs));del refs
 for label in [0,1]:
  im=next(im for im in scope['test'] if spec['expected_assets'][im]['label']==label);f,grid=features(ds,im);np.random.seed(0);keep=wrapper.compute_background_mask(f,grid,threshold=10,masking_type=spec['official_query_masking']).reshape(grid)
  raw=np.zeros(grid);sim,_=idx.search(normalize(f[keep.ravel()]),1);raw[keep]=1-sim[:,0]
  close(top(raw),lookup[ds,im]['scores']['AD_official'],2e-5)
  mapfile=next(e['path'] for e in maps if e['dataset']==ds and e['image']==im)
  with np.load(out/mapfile) as z:close(gaussian_filter(cv2.resize(raw,spec['expected_assets'][im]['size_wh'],interpolation=cv2.INTER_LINEAR),4),z['AD_official'],2e-5)
 del idx
ck(run['status']=='SCORES_SEALED' and run['error'] is None,'run complete')
ck(run['encoder_views']==2376+28+5283-run['cache_hits']+carry_extra,'exact forward budget accounting');ck(run['encoder_views']<=8000 and run['elapsed_seconds']<=7200 and run['gpu_peak_bytes']<=24*2**30,'run bounds')
critical_pairs=[dict(r,candidate_absolute_margin=abs(iel[r['dataset'],r['image'],'CropFusion_K']['score']-iel[r['dataset'],r['image'],'CropFusion_K']['threshold']),comparator_absolute_margin=abs(iel[r['dataset'],r['image'],r['comparator']]['score']-iel[r['dataset'],r['image'],r['comparator']]['threshold'])) for r in pairs if abs(iel[r['dataset'],r['image'],'CropFusion_K']['score']-iel[r['dataset'],r['image'],'CropFusion_K']['threshold'])<=4e-5 or abs(iel[r['dataset'],r['image'],r['comparator']]['score']-iel[r['dataset'],r['image'],r['comparator']]['threshold'])<=4e-5]
result=dict(margin_summary=margin_summary,critical_rows_2e_minus5=critical_2e5,critical_rows_4e_minus5=critical_4e5,critical_paired_changes_4e_minus5=critical_pairs,status='PASS_INDEPENDENT_RESULT_AUDIT',checks=checks,max_numeric_abs_error=maxerr,qualification_max_reported_error=qmax,qualification_rows=108,cache_entries=2090,accepted_cache=a['accepted_count'],normal_images=251,anomaly_images=128,prediction_rows=2274,paired_changes=len(pairs),encoder_views=run['encoder_views'],cache_hits=run['cache_hits'],elapsed_cpu_audit_seconds=time.monotonic()-start,new_encoder_views=0,new_gpu_calls=0,source_commit='see frozen execution source_receipt',scope='Recomputed all thresholds/image metrics/pixel histogram AUROC+AP and map scores/support; preserved masks/source hashes; raw cache fresh probes only source/receipt audited, not new re-encoding.',summary=list(summary.values()))
report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['summary','margin_summary','critical_rows_2e_minus5','critical_rows_4e_minus5','critical_paired_changes_4e_minus5']}))
