"""Audit the yx->xy boundary and diagnose corrected peak coverage on CPU.

Retains the earlier transposed-coordinate outputs as invalid historical evidence.
Does not repair or rerun a learned probe. All newly requested vectors are pending.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,csv,gzip,json,math,sys,tempfile,time,zipfile
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from prepare_latent_probe import sha,read,save,gzwrite
from latent_probe_core import locate
from diagnose_defect_evidence_location import footprint,writecsv
from region_scan import scan

def actual_peak_xy(record):
    y,x,y1,x1=record['boxes'][0]
    assert y1-y==x1-x==1 and 0<=x<448 and 0<=y<448
    return [x,y]

def run(repo,masks,initial,out,scratch):
    assert not out.exists();started=time.monotonic();s=repo/'research/outputs';a=np.zeros((7,11),np.float32);a[2,8]=9
    values,boxes=scan(a,widths=[1]);assert boxes==[[2,8,3,9]] and actual_peak_xy({'boxes':boxes})==[8,2]
    ip=read(initial/'protocol.json');assert sha(masks)==ip['masks_sha256']
    for n,h in ip['input_sha256'].items():assert sha(repo/n)==h
    ir=read(initial/'run/receipt.json')
    for n,h in ir['artifacts'].items():assert sha(initial/'run'/n)==h
    out.mkdir();protocol=dict(status='FROZEN_BEFORE_CORRECTED_COUNTS',source_sha256=sha(__file__),initial_protocol_sha256=sha(initial/'protocol.json'),initial_receipt_sha256=sha(initial/'run/receipt.json'),
        source_contract='region_scan.scan emits [y0,x0,y1,x1]; public point interfaces accept [x,y]. Conversion is explicit [box[1],box[0]].',
        synthetic_asymmetric_map='PASS_peak_y2_x8_maps_to_xy8_2',scope='Correct coordinate coverage and request inventory only; no corrected feature fits, no threshold selection, GPU0.',
        dependencies={n:sha(Path(__file__).parent/n) for n in ('region_scan.py','latent_probe_core.py','prepare_latent_probe.py','diagnose_defect_evidence_location.py')},inherited_input_sha256=ip['input_sha256'],masks_sha256=ip['masks_sha256'])
    save(out/'protocol.json',protocol)
    oldrows={ (r['class_name'],r['seed'],r['condition'],r['image']):r for r in read(initial/'run/rows.json.gz') }
    with gzip.open(s/'multiscale_region_v1/prediction/predictions.jsonl.gz','rt') as f:pred={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in map(json.loads,f)}
    req=read(s/'latent_information_probe_v1/execution/request.json.gz');query={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in req['queries']};spec={(r['image'],r['condition']):r for r in req['test']}
    blobs=collections.defaultdict(list)
    for r in read(s/'local_response_diagnosis_v1/map_extract/blobs.json.gz'):
        if r['group']=='test':blobs[r['class_name'],r['seed'],r['condition'],r['image']].append(r)
    side={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in read(s/'local_response_diagnosis_v1/map_extract/matches.json.gz')}
    index=read(s/'p3_crop_boundary_v1/evidence/crop6_v1/evaluation/index.json');lookup={(r['class_name'],r['condition'],r['image']):i for i,r in enumerate(index)}
    reuse={(r['image'],r['condition'],r['tile'],*r['token_xy']):i for i,r in enumerate(req['queries'])};points={}
    def add(image,condition,xy,role,component=None):
        v=spec[image,condition];loc=locate(xy,v['native_wh'],v['boxes_native']);k=(image,condition,loc['tile'],*loc['token_xy'])
        if k not in points:points[k]=dict(image=image,condition=condition,xy=xy,tile=loc['tile'],token_xy=loc['token_xy'],roles=[],GT_components=[],existing_query_index=reuse.get(k))
        if role not in points[k]['roles']:points[k]['roles'].append(role)
        if component is not None and component not in points[k]['GT_components']:points[k]['GT_components'].append(component)
        return loc
    for r in read(initial/'run/diagnostic_point_request.json.gz'):
        if 'GT_INTERIOR_ORACLE' in r['roles']:
            for cid in r['GT_components']:add(r['image'],r['condition'],r['xy'],'GT_INTERIOR_ORACLE',cid)
    grouped=collections.defaultdict(list)
    for k in pred:grouped[lookup[k[0],k[2],k[3]]].append(k)
    rows=[];components=[];affected=positive=correct_blob=wrong_blob=nominal_checks=0
    with tempfile.TemporaryDirectory(prefix='coordinate-audit-',dir=scratch) as tmp:
        with zipfile.ZipFile(masks) as z:z.extract('masks.npy',tmp)
        mm=np.load(Path(tmp)/'masks.npy',mmap_mode='r')
        for mi,kk in sorted(grouped.items()):
            assert time.monotonic()-started<600
            gt=mm[mi];cc,n=label(gt,np.ones((3,3),np.uint8));areas=np.bincount(cc.ravel(),minlength=n+1);small={i for i in range(1,n+1) if areas[i]<=196}
            for k in sorted(kk):
                prior=oldrows[k];pr=pred[k];q=query[k];xy=actual_peak_xy(pr);old=q['peak_xy'];changed=old!=xy;affected+=changed
                assert old==pr['boxes'][0][:2]
                bb=sorted(blobs[k],key=lambda r:(-r['features']['peak_over_pixel_threshold'],r['peak_xy'][1],r['peak_xy'][0],r['blob_id']))
                if bb:
                    positive+=1;assert xy==bb[0]['peak_xy'],'CORRECTED_POINT_NOT_FROZEN_BLOB_GLOBAL_MAX';correct_blob+=1;wrong_blob+=old in [r['peak_xy'] for r in bb]
                cand=[xy]
                for b in bb:
                    if b['peak_xy'] not in cand:cand.append(b['peak_xy'])
                point_ids=[];support_ids=[]
                for j,cxy in enumerate(cand[:5]):
                    loc=add(k[3],k[2],cxy,'CORRECTED_GLOBAL' if j==0 else 'BLIND_SECONDARY_TOP5');v=spec[k[3],k[2]];crop=v['boxes_native'][loc['tile']];rect=footprint(v['native_wh'],crop,loc['token_xy']);x0,y0,x1,y1=rect
                    if j==0:
                        # Independently rasterize native patch-edge intervals using pixel centers.
                        tx,ty=np.clip(loc['token_xy'],0,31);lo=np.floor([tx,ty]);hi=np.ceil([tx,ty])+1;w,h=v['native_wh'];cx0,cy0,cx1,cy1=crop
                        nx=(np.arange(448)+.5)*w/448;ny=(np.arange(448)+.5)*h/448
                        xs=np.flatnonzero((nx>=cx0+lo[0]*(cx1-cx0)/32)&(nx<cx0+hi[0]*(cx1-cx0)/32));ys=np.flatnonzero((ny>=cy0+lo[1]*(cy1-cy0)/32)&(ny<cy0+hi[1]*(cy1-cy0)/32))
                        assert rect==[int(xs[0]),int(ys[0]),int(xs[-1]+1),int(ys[-1]+1)];nominal_checks+=1
                    point_ids.append(int(cc[cxy[1],cxy[0]]));support_ids.append(set(np.unique(cc[y0:y1,x0:x1]))&small)
                cid=point_ids[0];row={k:v for k,v in prior.items() if not k.startswith('K') and k not in ('global_peak_xy','peak_in_small','peak_in_large','peak_in_background','global_nominal_support_small')}
                row.update(global_peak_xy=xy,legacy_sampled_xy=old,legacy_coordinate_wrong=changed,legacy_sampled_point_in_small=prior['peak_in_small'],legacy_nominal_support_small=prior['global_nominal_support_small'],peak_in_small=cid in small,peak_in_large=cid>0 and cid not in small,peak_in_background=cid==0,global_nominal_support_small=bool(support_ids[0]))
                row['INVALID_OLD_DIRECTION_oracle_new_small_FN']=row.pop('DIRECTION_oracle_new_small_FN');row['INVALID_OLD_DIRECTION_oracle_rescued_small_FN']=row.pop('DIRECTION_oracle_rescued_small_FN')
                for budget in (1,3,5):
                    ids=set(point_ids[:budget])&small;support=set().union(*support_ids[:budget]);row.update({f'K{budget}_candidate_count':min(budget,len(cand)),f'K{budget}_small_point_hit':bool(ids),f'K{budget}_small_point_components':len(ids),f'K{budget}_nominal_support_hit':bool(support),f'K{budget}_nominal_support_components':len(support)})
                rows.append(row)
                hit={g['component_id'] for b in side[k]['blob_matches'] for g in b['gt_intersections'] if g['small']}
                for c in sorted(small):components.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],component_id=c,area=int(areas[c]),HF_alarm=row['HF_alarm'],legacy_sampled_point_hit=int(cc[old[1],old[0]])==c,correct_global_point_hit=cid==c,correct_nominal_support_hit=c in support_ids[0],positive_blob_overlap=c in hit,**{f'K{budget}_point_hit':c in point_ids[:budget] for budget in (1,3,5)}))
        del mm
    cohorts={'all_small':lambda r:r['has_small'],'only_small':lambda r:r['only_small'],'HF_small_FN':lambda r:r['has_small'] and not r['HF_alarm'],'HF_small_TP':lambda r:r['has_small'] and r['HF_alarm'],'INVALID_OLD_DIRECTION_new_small_FN':lambda r:r['INVALID_OLD_DIRECTION_oracle_new_small_FN'],'normal_FP':lambda r:r['label']==0 and r['HF_alarm'],'normal_TN':lambda r:r['label']==0 and not r['HF_alarm']}
    fields=['peak_in_small','peak_in_large','peak_in_background','global_nominal_support_small','legacy_sampled_point_in_small','legacy_nominal_support_small','any_positive_blob_small_overlap']+[f'K{k}_{v}' for k in (1,3,5) for v in ('small_point_hit','nominal_support_hit','small_point_components','nominal_support_components')]
    summary=[]
    for cls in ['all']+sorted({r['class_name'] for r in rows}):
        for condition in ['all']+sorted({r['condition'] for r in rows}):
            for name,select in cohorts.items():
                rr=[r for r in rows if select(r) and (cls=='all' or r['class_name']==cls) and (condition=='all' or r['condition']==condition)]
                summary.append(dict(class_name=cls,condition=condition,cohort=name,observations=len(rr),unique_originals=len({r['image'] for r in rr}),small_components=sum(r['small_components'] for r in rr),**{f:sum(r[f] for r in rr) for f in fields},**{f'K{k}_total_candidates':sum(r[f'K{k}_candidate_count'] for r in rr) for k in (1,3,5)}))
    pp=list(points.values());missing=[r for r in pp if r['existing_query_index'] is None];globalp=[r for r in pp if 'CORRECTED_GLOBAL' in r['roles']];globalmissing=[r for r in globalp if r['existing_query_index'] is None]
    budget=dict(status='MISSING_POINT_FEATURES_GPU_NOT_AUTHORIZED',all_requested_points=len(pp),exact_cached_points=len(pp)-len(missing),missing_points=len(missing),combined_missing_H_views=len({(r['image'],r['condition'],r['tile']) for r in missing}),corrected_global_points=len(globalp),corrected_global_exact_reuse=len(globalp)-len(globalmissing),corrected_global_missing_points=len(globalmissing),corrected_global_missing_H_views=len({(r['image'],r['condition'],r['tile']) for r in globalmissing}),new_reference_views=0,optional_parity_views=24,query_payload_bytes=len(missing)*384*4,GPU_authorized=False,limits='Only exact sampled query points reusable. Reencoding needed even if an old discarded grid covered that tile. GT anchors diagnose location, not a deployable score or complete representation upper bound.')
    erratum=dict(status='CONFIRMED_COORDINATE_CONTRACT_ERROR_RETRACT_LATENT_CONCLUSION',wrong_source='scripts/research/prepare_latent_probe.py:37',source_box_order='y0,x0,y1,x1',wrong_parse='x0,y0,x1,y1',affected_observations=affected,total_observations=11520,positive_blob_rows=positive,corrected_peak_equals_highest_blob_peak=correct_blob,old_sampled_point_matches_any_blob_peak=wrong_blob,
        invalid_scientific_conclusions=['latent_information_probe_v1 direction/instance qualification and interpretation as HF-peak probes','defect_evidence_location_v1 initial run labels of global peak and candidate budgets'],
        valid_numeric_scope='Old scores and metrics remain reproducible for vectors at transposed locations. Their arithmetic PASS does not validate intended sampling.',
        unaffected=['Original HF/scalar scores and region_scan evaluation use yx correctly','Earlier blob/RGB/context analyses use explicit peak_xy','DINO normal parity, new normal reference arrays and nearest-neighbor arithmetic remain reusable'],
        remedy='Explicit yx->xy adapter, asymmetric-map contract test and all6469 positive-blob cross-checks. Preserve old outputs; new feature encoding/matching/fits required before evaluating the intended vector hypothesis.',GPU_calls=0,new_model_fits=0)
    gzwrite(out/'rows.json.gz',rows);gzwrite(out/'components.json.gz',components);gzwrite(out/'point_request.json.gz',pp);writecsv(out/'summary.csv',summary);save(out/'feature_reuse_budget.json',budget);save(out/'erratum.json',erratum)
    save(out/'receipt.json',dict(status='COMPLETE_CORRECTED_COORDINATE_CPU_DIAGNOSIS',source_sha256=sha(__file__),protocol_sha256=sha(out/'protocol.json'),initial_receipt_sha256=sha(initial/'run/receipt.json'),rows=len(rows),nominal_footprint_independent_raster_checks=nominal_checks,positive_blob_coordinate_contract_checks=correct_blob,elapsed_seconds=time.monotonic()-started,GPU_calls=0,encoder_calls=0,fits=0,corrected_latent_effect='NOT_RUN_NO_CONCLUSION',artifacts={f.name:sha(f) for f in out.iterdir()}))
    print(json.dumps(dict(erratum=erratum,budget=budget,overall=[r for r in summary if r['class_name']==r['condition']=='all']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','masks','initial','output','scratch'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.repo,a.masks,a.initial,a.output,a.scratch)
