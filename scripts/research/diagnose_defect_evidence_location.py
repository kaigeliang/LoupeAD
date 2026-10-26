"""CPU-only localization audit of frozen peaks, nominal token footprints and GT.

freeze pins the retrospective diagnostic before aggregation. run never fits a
model or changes a threshold. GT anchors are diagnostic export requests only.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,csv,gzip,hashlib,json,math,sys,tempfile,time,zipfile
from pathlib import Path
import numpy as np
from scipy.ndimage import label,find_objects,distance_transform_edt
import scipy
from prepare_latent_probe import sha,read,save,gzwrite
from latent_probe_core import locate

BASE='research/outputs/'
FILES=[BASE+'local_response_diagnosis_v1/map_extract/'+n for n in ('receipt.json','images.json.gz','blobs.json.gz','matches.json.gz')]+[
BASE+'p3_crop_boundary_v1/evidence/crop6_v1/evaluation/index.json',BASE+'multiscale_region_v1/prediction/predictions.jsonl.gz',BASE+'multiscale_region_v1/results/paired_images.csv.gz',
BASE+'cached_information_probe_v1/rows.json',BASE+'latent_information_probe_v1/execution/request.json.gz',BASE+'latent_information_probe_v1/execution/protocol.json',BASE+'latent_information_probe_v1/run/scores.npz',BASE+'latent_information_probe_v1/run/receipt.json',BASE+'latent_information_probe_v1/encoding/references.json']
def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']
def writecsv(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def footprint(wh,box,token_xy):
    # Nominal input-patch support of nonzero bilinear weights, NOT ViT receptive field.
    x,y=np.clip(token_xy,0,31);a,b=int(np.floor(x)),int(np.floor(y));c,d=int(np.ceil(x)),int(np.ceil(y));w,h=wh;x0,y0,x1,y1=box
    left=(x0+a*(x1-x0)/32)*448/w;right=(x0+(c+1)*(x1-x0)/32)*448/w
    top=(y0+b*(y1-y0)/32)*448/h;bottom=(y0+(d+1)*(y1-y0)/32)*448/h
    return [max(0,math.ceil(left-.5)),max(0,math.ceil(top-.5)),min(448,math.ceil(right-.5)),min(448,math.ceil(bottom-.5))]
def freeze(repo,masks,stage):
    assert not stage.exists();assert sha(masks)=='854ad7ccdd0c52431b9352c6203cd679e71582ddf326d5a0bf4baf9c86cc1e47'
    receipt=read(repo/FILES[0]);folder=repo/(BASE+'local_response_diagnosis_v1/map_extract')
    for n in ('images.json.gz','blobs.json.gz','matches.json.gz'):assert sha(folder/n)==receipt['output_sha256'][n]
    assert sha(repo/FILES[4])=='234a54e3796511011999ff47a01347b0878acf23c7c3aca34efd90140294a75a'
    assert footprint((448,448),[0,0,448,448],[0.,0.])==[0,0,14,14]
    assert footprint((448,448),[0,0,448,448],[.5,.5])==[0,0,28,28]
    stage.mkdir(parents=True)
    save(stage/'protocol.json',dict(version='DEFECT_EVIDENCE_LOCATION_DIAGNOSTIC_V1',state='FROZEN_BEFORE_NEW_AGGREGATION',source_sha256=sha(__file__),input_sha256={n:sha(repo/n) for n in FILES},masks_sha256=sha(masks),
        dependency_sha256={n:sha(Path(__file__).parent/n) for n in ('prepare_latent_probe.py','latent_probe_core.py')},population='All960 old development originals /11520 seed-condition observations. No new holdout.',
        small='8-connected components with area<=196 on exact old448 mask. Verify all sidecar components and blob peak memberships.',
        candidates='K=1,3,5 fixed. Global HF peak first, then distinct positive-blob peaks sorted by descending frozen peak/pixel-threshold, row-major ties. If no positive blobs, only global point. Report actual candidate counts; no below-threshold secondary peak enumeration.',
        measurements=['point inside small/large/background','nominal bilinear-token input footprint intersects small; not effective receptive field or proof of encoded information','any old positive blob intersects small','candidate K point and nominal-footprint coverage','actual HF FN versus TP, only-small subset and fixed prior DIRECTION oracle new/rescued small FN'],
        GT_anchor='One farthest-interior pixel per small component, row-major tie, selected from GT only. Diagnostic feature request, never deployable candidate or detection score.',
        reuse='Compare exact image/condition/tile/token-coordinate request keys to saved prior global-peak query vectors. Full test grids were discarded; matching tile alone does not make new points available. Existing71 normal reference arrays may be reused after live identity check.',
        scope='Localization and coverage diagnosis only. No fit, feature separability claim, new classifier, threshold, or GPU. GT-conditioned coverage is not anomaly detection performance; normal hotspot count is not new FPR.',
        resources={'CPU_threads':2,'max_wall_seconds':600,'GPU_calls':0,'encoder_calls':0}))
    print('FROZEN_CPU_LOCATION_PROTOCOL')

def run(repo,masks,stage,out,scratch):
    assert not out.exists();start=time.monotonic();p=read(stage/'protocol.json');assert p['source_sha256']==sha(__file__) and sha(masks)==p['masks_sha256']
    for n,h in p['input_sha256'].items():assert sha(repo/n)==h,n
    for n,h in p['dependency_sha256'].items():assert sha(Path(__file__).parent/n)==h
    src=repo/(BASE+'local_response_diagnosis_v1/map_extract');img={key(r):r for r in read(src/'images.json.gz') if r['group']=='test'};matches={key(r):r for r in read(src/'matches.json.gz')};blobs=collections.defaultdict(list)
    for r in read(src/'blobs.json.gz'):
        if r['group']=='test':blobs[key(r)].append(r)
    index=read(repo/FILES[4]);lookup={(r['class_name'],r['condition'],r['image']):i for i,r in enumerate(index)}
    with gzip.open(repo/FILES[5],'rt') as f:pred={key(r):r for r in map(json.loads,f)}
    with gzip.open(repo/FILES[6],'rt') as f:paired={key(r):r for r in csv.DictReader(f)}
    prior=read(repo/FILES[7]);request=read(repo/FILES[8]);queries={key(r):r for r in request['queries']};test={(r['image'],r['condition']):r for r in request['test']}
    score=np.load(repo/FILES[10])['LOCO'];decisions=np.zeros(score.shape,bool)
    cells=collections.defaultdict(list)
    for i,r in enumerate(prior):cells[(r['class_name'],r['seed'],r['condition'])].append(i)
    for ii in cells.values():
        neg=[i for i in ii if prior[i]['label']==0];rank=(95*len(neg)+99)//100-1
        for j in range(score.shape[1]):decisions[ii,j]=score[ii,j]>np.sort(score[neg,j])[rank]
    learned={key(r):dict(new=bool(decisions[i,0] and not decisions[i,2] and r['has_small']),rescued=bool(not decisions[i,0] and decisions[i,2] and r['has_small'])) for i,r in enumerate(prior)}
    assert len(img)==len(matches)==len(pred)==len(paired)==len(queries)==11520
    rows=[];component_rows=[];points={};component_checks=blob_checks=0;geometry_checks=0
    reuse_keys={(r['image'],r['condition'],r['tile'],*r['token_xy']):i for i,r in enumerate(request['queries'])}
    def add_point(image,condition,xy,role,component=None):
        spec=test[image,condition];loc=locate(xy,spec['native_wh'],spec['boxes_native']);k=(image,condition,loc['tile'],*loc['token_xy'])
        if k not in points:points[k]=dict(image=image,condition=condition,xy=xy,tile=loc['tile'],token_xy=loc['token_xy'],roles=[],GT_components=[],existing_query_index=reuse_keys.get(k))
        if role not in points[k]['roles']:points[k]['roles'].append(role)
        if component is not None and component not in points[k]['GT_components']:points[k]['GT_components'].append(component)
        return loc
    bymask=collections.defaultdict(list)
    for k in img:bymask[lookup[k[0],k[2],k[3]]].append(k)
    with tempfile.TemporaryDirectory(prefix='mask-unpack-',dir=scratch) as tmp:
        with zipfile.ZipFile(masks) as z:
            assert z.namelist()==['masks.npy'];z.extract('masks.npy',tmp)
        mm=np.load(Path(tmp)/'masks.npy',mmap_mode='r');assert mm.shape==(3840,448,448)
        for count,(mi,kk) in enumerate(sorted(bymask.items())):
            assert time.monotonic()-start<600
            gt=mm[mi];e=index[mi];assert np.isin(gt,[0,1]).all() and int(gt.sum())==e['mask448_pixels']
            cc,num=label(gt,np.ones((3,3),np.uint8));areas=np.bincount(cc.ravel(),minlength=num+1);boxes=find_objects(cc);small={i for i in range(1,num+1) if areas[i]<=196};large=set(range(1,num+1))-small
            expected=[dict(component_id=i,area=int(areas[i]),small=i in small,bbox_xyxy=[b[1].start,b[0].start,b[1].stop,b[0].stop]) for i,b in enumerate(boxes,1)]
            anchors={}
            for cid in small:
                box=boxes[cid-1];patch=np.pad(cc[box]==cid,1);dt=distance_transform_edt(patch);yy,xx=np.unravel_index(int(np.argmax(dt)),dt.shape);xy=[int(xx-1+box[1].start),int(yy-1+box[0].start)];assert cc[xy[1],xy[0]]==cid;anchors[cid]=xy
                add_point(e['image'],e['condition'],xy,'GT_INTERIOR_ORACLE',cid)
            for k in sorted(kk):
                m=matches[k];b=blobs[k];q=queries[k];pr=pred[k];im=img[k];meta=paired[k];assert m['GT_row']==mi and m['gt_components']==expected;component_checks+=len(expected)
                assert abs(im['HF_max']-pr['region'][0])<1e-6;xy=q['peak_xy'];assert xy==pr['boxes'][0][:2]
                px,py=xy;cid=int(cc[py,px]);assert bool(small)==(meta['has_small']=='True');assert im['predictions']['HiFusion']==pr['decisions']['HF']
                bm={r['blob_id']:r for r in m['blob_matches']};assert set(bm)=={r['blob_id'] for r in b}
                for bb in b:
                    x,y=bb['peak_xy'];gc=int(cc[y,x]);assert gc==bm[bb['blob_id']]['peak_gt_component_id'];assert (gc in small)==bm[bb['blob_id']]['is_small_peak'];blob_checks+=1
                ordered=sorted(b,key=lambda r:(-r['features']['peak_over_pixel_threshold'],r['peak_xy'][1],r['peak_xy'][0],r['blob_id']))
                candidates=[xy]
                for bb in ordered:
                    if bb['peak_xy'] not in candidates:candidates.append(bb['peak_xy'])
                candidate_ids=[];support_ids=[]
                for cxy in candidates[:5]:
                    loc=add_point(k[3],k[2],cxy,'BLIND_TOP5');spec=test[k[3],k[2]];box=footprint(spec['native_wh'],spec['boxes_native'][loc['tile']],loc['token_xy']);x0,y0,x1,y1=box
                    ids=set(np.unique(cc[y0:y1,x0:x1]))&small;candidate_ids.append(int(cc[cxy[1],cxy[0]]));support_ids.append(ids)
                    if cxy==xy:assert loc['tile']==q['tile'] and loc['token_xy']==q['token_xy'];geometry_checks+=1
                blob_hit={g['component_id'] for bb in m['blob_matches'] for g in bb['gt_intersections'] if g['small']}
                any_blob_peak=any(bb['is_small_peak'] for bb in m['blob_matches'])
                row=dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],label=m['label'],has_small=bool(small),only_small=bool(small) and not large,HF_alarm=pr['decisions']['HF'],small_components=len(small),positive_blobs=len(b),global_peak_xy=xy,peak_in_small=cid in small,peak_in_large=cid in large,peak_in_background=cid==0,global_nominal_support_small=bool(support_ids[0]),any_positive_blob_small_overlap=bool(blob_hit),any_positive_blob_peak_in_small=any_blob_peak,old_small_local_hits=int(meta['small_local_hits']),DIRECTION_oracle_new_small_FN=learned[k]['new'],DIRECTION_oracle_rescued_small_FN=learned[k]['rescued'])
                assert len(blob_hit)==row['old_small_local_hits']
                for budget in (1,3,5):
                    ids=set(candidate_ids[:budget])&small;support=set().union(*support_ids[:budget]);row.update({f'K{budget}_candidate_count':min(budget,len(candidates)),f'K{budget}_small_point_hit':bool(ids),f'K{budget}_small_point_components':len(ids),f'K{budget}_nominal_support_hit':bool(support),f'K{budget}_nominal_support_components':len(support)})
                rows.append(row)
                for c in sorted(small):component_rows.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],component_id=c,area=int(areas[c]),GT_anchor_xy=anchors[c],HF_alarm=row['HF_alarm'],global_peak_hit=cid==c,global_nominal_support_hit=c in support_ids[0],positive_blob_overlap=c in blob_hit,**{f'K{budget}_point_hit':c in candidate_ids[:budget] for budget in (1,3,5)}))
            if (count+1)%640==0:print(json.dumps(dict(stage='mask_geometry',image_conditions=count+1,elapsed=time.monotonic()-start)),flush=True)
        del mm
    cohorts={'all_small':lambda r:r['has_small'],'only_small':lambda r:r['only_small'],'HF_small_FN':lambda r:r['has_small'] and not r['HF_alarm'],'HF_small_TP':lambda r:r['has_small'] and r['HF_alarm'],'DIRECTION_oracle_new_small_FN':lambda r:r['DIRECTION_oracle_new_small_FN'],'DIRECTION_oracle_rescued_small_FN':lambda r:r['DIRECTION_oracle_rescued_small_FN'],'normal_FP':lambda r:r['label']==0 and r['HF_alarm'],'normal_TN':lambda r:r['label']==0 and not r['HF_alarm']}
    summaries=[];fields=['peak_in_small','peak_in_large','peak_in_background','global_nominal_support_small','any_positive_blob_small_overlap','any_positive_blob_peak_in_small']+[f'K{k}_{suffix}' for k in (1,3,5) for suffix in ('small_point_hit','nominal_support_hit','small_point_components','nominal_support_components')]
    for cls in ['all']+sorted({r['class_name'] for r in rows}):
        for condition in ['all']+sorted({r['condition'] for r in rows}):
            for name,select in cohorts.items():
                subset=[r for r in rows if select(r) and (cls=='all' or r['class_name']==cls) and (condition=='all' or r['condition']==condition)]
                summaries.append(dict(class_name=cls,condition=condition,cohort=name,observations=len(subset),unique_originals=len({r['image'] for r in subset}),small_components=sum(r['small_components'] for r in subset),**{f:sum(r[f] for r in subset) for f in fields},**{f'K{k}_total_candidates':sum(r[f'K{k}_candidate_count'] for r in subset) for k in (1,3,5)}))
    all_points=list(points.values());missing=[r for r in all_points if r['existing_query_index'] is None];views={(r['image'],r['condition'],r['tile']) for r in missing};reqpoints=collections.Counter(role for r in all_points for role in r['roles'])
    budget=dict(status='POINT_REQUEST_ONLY_NOT_ENCODING_AUTHORIZATION',unique_points=len(all_points),exact_cached_query_points=len(all_points)-len(missing),missing_points=len(missing),missing_unique_H_views=len(views),roles=dict(reqpoints),new_reference_encoding_views=0,reference_reuse_requires_live_hash_verification=True,proposed_point_vector_bytes=len(missing)*384*4,query_full_grids_retained=False,scope='GT-oracle and blind-top5 points only; complete defective-region features and separability not evaluated. A shared tile with earlier encoding is not a cached new point.',GPU_authorized=False)
    out.mkdir();gzwrite(out/'rows.json.gz',rows);gzwrite(out/'components.json.gz',component_rows);writecsv(out/'summary.csv',summaries);gzwrite(out/'diagnostic_point_request.json.gz',all_points);save(out/'feature_reuse_budget.json',budget)
    assert len(rows)==11520 and geometry_checks==11520 and 'torch' not in sys.modules
    save(out/'receipt.json',dict(status='COMPLETE_CPU_LOCATION_DIAGNOSIS',protocol_sha256=sha(stage/'protocol.json'),source_sha256=sha(__file__),observations=11520,unique_originals=960,mask_rows=3840,component_sidecar_checks=component_checks,blob_peak_GT_checks=blob_checks,global_geometry_checks=geometry_checks,small_component_observations=len(component_rows),runtime={'numpy':np.__version__,'scipy':scipy.__version__},elapsed_seconds=time.monotonic()-start,GPU_calls=0,encoder_calls=0,model_fits=0,representation_separability='NOT_EVALUATED_MISSING_GT_AND_SECONDARY_POINT_FEATURES',artifacts={f.name:sha(f) for f in out.iterdir()}))
    print(json.dumps(dict(budget=budget,overall=[r for r in summaries if r['class_name']==r['condition']=='all']),indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('mode',choices=['freeze','run']);a.add_argument('--repo',type=Path,default=Path('.'));a.add_argument('--masks',type=Path,required=True);a.add_argument('--stage',type=Path,required=True);a.add_argument('--output',type=Path);a.add_argument('--scratch',type=Path);v=a.parse_args()
    if v.mode=='freeze':freeze(v.repo,v.masks,v.stage)
    else:run(v.repo,v.masks,v.stage,v.output,v.scratch)
