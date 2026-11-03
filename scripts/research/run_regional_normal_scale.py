"""Frozen eight-system normal regional scale pilot; CPU only, no model calls.

prepare seals fit/calibration outputs before query map/GT access. evaluate keeps
query-normal matched-cost oracle results separate from deployable predictions.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='2'
import numpy as np
import torch
from scipy.ndimage import label, find_objects
torch.set_num_threads(2)
ARMS=['mask16','raw16','soft_half16','region2_16','shifted_region2_16','mask32','raw32','soft_half32']
PIXEL=['pixel_ap','pixel_auroc','aupro_005','aupro_030']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def setup(path):
    p=read(path);assert p['status']=='FROZEN' and sha(__file__)==p['runner_sha256']
    assert sha(Path(path).parent/'design.json')==p['design_sha256']
    assert p['arms']==ARMS and p['seeds']==[17,29,43] and p['alpha']==.001
    parent=Path(p['parent_run'])
    for f,h in p['parent_inputs'].items():assert sha(parent/f)==h,f
    legacy=module(parent/'source/run_capsules_calibration.py','frozen_calibration')
    env=legacy.setup(parent/'source/protocol.json')
    _,post,render,old,source,cache,_,selection,prepared=env
    rows=[r for r in read(cache/'manifest.json') if r['class_name']=='capsules']
    assert len(rows)==56 and {x:sum(r['role']==x for r in rows) for x in ['fit','cal','query']}=={'fit':16,'cal':16,'query':24}
    assert len({r['image'] for r in rows})==len({r['rgb_sha256'] for r in rows})==56
    render.verify_arrays(cache,rows)
    for r in rows:assert sha(source/prepared[r['image']]['local_path'])==r['rgb_sha256']==prepared[r['image']]['sha256']
    refs={im for seed in p['seeds'] for im in selection['classes']['capsules']['references'][str(seed)]['4']}
    assert not refs&{r['image'] for r in rows}
    assert not {prepared[im]['sha256'] for im in refs}&{r['rgb_sha256'] for r in rows}
    for im in refs:assert sha(source/prepared[im]['local_path'])==prepared[im]['sha256']
    p['_protocol_sha256']=sha(path)
    return p,parent,legacy,post,render,old,source,cache,rows,selection,prepared


def base_maps(rows,cache,render,si):
    out=[]
    for r in rows:
        with np.load(cache/r['file']) as z:
            shape=tuple(int(x) for x in z['original_hw'])
            raw=render.render(render.grid_from(z,si,False),shape,4)
            masked=render.render(render.grid_from(z,si,True),shape,4)
            zone=torch.nn.functional.interpolate(torch.from_numpy(z['keep'].astype(np.float32))[None,None],size=shape,mode='nearest')[0,0].numpy()>0
        shifted=np.roll(zone,(shape[0]//2,shape[1]//2),axis=(0,1))
        assert shifted.sum()==zone.sum() and np.all(raw>=masked)
        out.append(dict(raw=raw,masked=masked,zone=zone,shifted=shifted))
    return out


def weighted_quantile(arrays,q=.99):
    arrays=[a for a in arrays if a.size]
    if not arrays:return None
    def val(b):return np.asarray(b,dtype=np.uint32).view(np.float32).item()
    def cdf(t):return float(np.mean([np.searchsorted(a,np.float32(t),side='right')/a.size for a in arrays]))
    lo=0;hi=int(np.asarray(max(float(a[-1]) for a in arrays),dtype=np.float32).view(np.uint32))
    while lo<hi:
        mid=(lo+hi)//2
        if cdf(val(mid))>=q:hi=mid
        else:lo=mid+1
    x=val(lo);prev=None if lo==0 else val(lo-1)
    assert cdf(x)>=q and (prev is None or cdf(prev)<q)
    # Minimal float32 CDF step must be an observed sample, not an interpolant.
    assert any(np.searchsorted(a,x,'right')>np.searchsorted(a,x,'left') for a in arrays)
    return dict(value=x,cdf=cdf(x),previous_float32=prev,previous_cdf=None if prev is None else cdf(prev),sources=len(arrays),pixels=[int(a.size) for a in arrays])


def fit_scale(base,ids,shifted=False):
    key='shifted' if shifted else 'zone'
    arrays={z:[np.sort(b['raw'][b[key]==z]) for b in base] for z in [0,1]}
    glob=[np.sort(b['raw'].ravel()) for b in base]
    return scale_from_sorted(arrays,glob,ids)


def scale_from_sorted(arrays,glob,ids):
    q={str(z):weighted_quantile(arrays[z]) for z in [0,1]};g=weighted_quantile(glob)
    valid=g is not None and g['value']>0 and all(q[str(z)] is not None and q[str(z)]['sources']>=8 and q[str(z)]['value']>0 for z in [0,1])
    support={str(z):[dict(image=im,pixels=int(a.size)) for im,a in zip(ids,arrays[z])] for z in [0,1]}
    return dict(q=q,global_q=g,support=support,fallback=not valid,relative_q1_over_q0=q['1']['value']/q['0']['value'] if valid else None,
                factors=[g['value']/q[str(z)]['value'] for z in [0,1]] if valid else [1.,1.])


def transform(b,arm,scales):
    if arm.startswith('mask'):m=b['masked']
    elif arm.startswith('raw'):m=b['raw']
    elif arm.startswith('soft_half'):m=(b['raw'].astype(np.float64)*np.where(b['zone'],1.,.5)).astype(np.float32)
    else:
        rec=scales[arm];zone=b['shifted'] if arm.startswith('shifted') else b['zone']
        m=(b['raw'].astype(np.float64)*np.asarray(rec['factors'],np.float64)[zone.astype(np.int8)]).astype(np.float32)
    assert m.dtype==np.float32 and np.isfinite(m).all() and m.min()>=0
    return m


def prepare(env,out):
    start=time.monotonic();p,parent,legacy,post,render,old,source,cache,rows,selection,prepared=env
    fit=sorted([r for r in rows if r['role']=='fit'],key=lambda r:r['image']);cal=sorted([r for r in rows if r['role']=='cal'],key=lambda r:r['image'])
    scales=[];fitloo=[];thresholds=[];calloo=[];profiles=[];parity=[]
    prior={(r['seed'],r['arm']):r for r in read(parent/'prepare01/thresholds.json') if r['policy']=='meanfp'}
    for si,seed in enumerate(p['seeds']):
        fb=base_maps(fit,cache,render,si);cb=base_maps(cal,cache,render,si);sc={}
        for arm in ['region2_16','shifted_region2_16']:
            rec=fit_scale(fb,[r['image'] for r in fit],arm.startswith('shifted'));sc[arm]=rec;scales.append(dict(seed=seed,arm=arm,**rec))
        arrays={z:[np.sort(b['raw'][b['zone']==z]) for b in fb] for z in [0,1]};glob=[np.sort(b['raw'].ravel()) for b in fb]
        for i,r in enumerate(fit):
            reduced=scale_from_sorted({z:[a for j,a in enumerate(arrays[z]) if j!=i] for z in [0,1]},[a for j,a in enumerate(glob) if j!=i],[x['image'] for j,x in enumerate(fit) if j!=i])
            fitloo.append(dict(seed=seed,removed=r['image'],**reduced))
        for arm in ARMS:
            rr=cal+fit if arm.endswith('32') else cal;bb=cb+fb if arm.endswith('32') else cb
            maps=[transform(b,arm,sc) for b in bb];sorts=[np.sort(m.ravel()) for m in maps]
            sol=legacy.minimum_threshold(sorts,p['alpha']);thresholds.append(dict(seed=seed,arm=arm,cal_ids=[r['image'] for r in rr],**sol))
            for r,m in zip(rr,maps):profiles.append(dict(seed=seed,arm=arm,image=r['image'],fp_area=float((m>sol['threshold']).mean())))
            if arm in ['mask16','raw16']:
                oldarm='mask_s4' if arm=='mask16' else 'raw_s4';assert sol['threshold']==prior[seed,oldarm]['threshold'];parity.append(dict(seed=seed,arm=arm,threshold=sol['threshold']))
            if arm in ['region2_16','mask16','raw16']:
                for i,r in enumerate(rr):
                    s=legacy.minimum_threshold([a for j,a in enumerate(sorts) if i!=j],p['alpha'])
                    calloo.append(dict(seed=seed,arm=arm,removed=r['image'],heldout_fp=legacy.fp([sorts[i]],s['threshold'])[0],**s))
            print('PREPARED',seed,arm,round(time.monotonic()-start,2),flush=True)
            assert time.monotonic()-start<p['resources']['prepare_seconds']
    for name,x in [('scales.json',scales),('fit_loo.json',fitloo),('thresholds.json',thresholds),('cal_loo.json',calloo),('normal_profiles.json',profiles),('baseline_parity.json',parity)]:save(out/name,x)
    assert len(scales)==6 and len(fitloo)==48 and len(thresholds)==24 and len(calloo)==144
    assert not torch.cuda.is_initialized() and time.monotonic()-start<p['resources']['prepare_seconds']
    save(out/'seal.json',dict(status='NORMAL_ONLY_FIT_AND_CAL_SEALED',protocol_sha256=p['_protocol_sha256'],runner_sha256=sha(__file__),cache_manifest_sha256=sha(cache/'manifest.json'),fit_ids=[r['image'] for r in fit],cal_ids=[r['image'] for r in cal],verified_arrays=56,verified_rgb=56,gt_decodes=0,query_maps_rendered=0,model_forwards=0,gpu_used=False,elapsed_seconds=time.monotonic()-start,output_sha256={f.name:sha(f) for f in out.iterdir()}))


def summary(obs,components,metrics):
    out=[]
    for arm in ARMS:
        mm=[r for r in metrics if r['arm']==arm]
        for mode in ['native','oracle_old','oracle_mean']:
            oo=[r for r in obs if r['arm']==arm and r['mode']==mode];cc=[r for r in components if r['arm']==arm and r['mode']==mode];small=[r for r in cc if r['small']]
            normal=[r['fp_area'] for r in oo if not r['anomaly']];anomaly=[r['gt_pixel_recall'] for r in oo if r['anomaly']]
            assert len(oo)==72 and len(small)==45
            out.append(dict(arm=arm,mode=mode,normal_fp_mean=float(np.mean(normal)),normal_fp_max=max(normal),gt_pixel_recall=float(np.mean(anomaly)),all_region_coverage=float(np.mean([r['coverage'] for r in cc])),small_hits=sum(r['hit'] for r in small),small_joint_hits=sum(r['joint'] for r in small),small_events=len(small),**{k:float(np.mean([r[k] for r in mm])) for k in PIXEL}))
    return out


def paired(obs,components,p):
    rng=np.random.default_rng(p['bootstrap_seed']);result=[]
    for control in [a for a in ARMS if a!='region2_16']:
        for mode in ['native','oracle_old','oracle_mean']:
            l={(r['image'],r['seed']):r for r in obs if r['arm']=='region2_16' and r['mode']==mode};r={(r['image'],r['seed']):r for r in obs if r['arm']==control and r['mode']==mode};assert l.keys()==r.keys()
            source=[]
            for im in sorted({k[0] for k in l}):
                keys=[(im,s) for s in p['seeds']];y=l[keys[0]]['anomaly'];field='gt_pixel_recall' if y else 'fp_area'
                source.append(dict(image=im,anomaly=y,delta=float(np.mean([l[k][field]-r[k][field] for k in keys]))))
            lc={(x['image'],x['seed'],x['component']):x for x in components if x['arm']=='region2_16' and x['mode']==mode and x['small']};rc={(x['image'],x['seed'],x['component']):x for x in components if x['arm']==control and x['mode']==mode and x['small']};assert lc.keys()==rc.keys()
            row=dict(candidate='region2_16',control=control,mode=mode,source_deltas=source,gained=[list(k) for k in sorted(lc) if lc[k]['hit'] and not rc[k]['hit']],lost=[list(k) for k in sorted(lc) if rc[k]['hit'] and not lc[k]['hit']])
            for y,name in [(False,'normal_fp'),(True,'gt_pixel_recall')]:
                values=np.array([x['delta'] for x in source if x['anomaly']==y]);row[name+'_difference']=float(values.mean());row[name+'_leave_one_source_out']=[float(np.delete(values,i).mean()) for i in range(len(values))]
                if mode=='native':
                    draw=rng.integers(len(values),size=(p['bootstrap_draws'],len(values)));row[name+'_conditional_interval']=np.quantile(values[draw].mean(1),[.025,.975]).tolist()
            images=sorted({k[0] for k in lc});num=np.array([sum(int(lc[k]['hit'])-int(rc[k]['hit']) for k in lc if k[0]==im)/3 for im in images]);den=np.array([sum(k[0]==im for k in lc)/3 for im in images]);row['small_hit_rate_difference']=float(num.sum()/den.sum())
            if mode=='native':
                draw=rng.integers(len(images),size=(p['bootstrap_draws'],len(images)));row['small_hit_conditional_interval']=np.quantile(num[draw].sum(1)/den[draw].sum(1),[.025,.975]).tolist()
            else:row['role']='QUERY_NORMAL_ORACLE_NO_EXTERNAL_GENERALIZATION_CI'
            result.append(row)
    return result


def evaluate(env,out,prepared_dir):
    import cv2
    start=time.monotonic();p,parent,legacy,post,render,old,source,cache,rows,selection,prepared=env
    seal=read(prepared_dir/'seal.json');assert seal['status']=='NORMAL_ONLY_FIT_AND_CAL_SEALED' and seal['gt_decodes']==seal['query_maps_rendered']==0
    assert seal['protocol_sha256']==p['_protocol_sha256'] and seal['runner_sha256']==sha(__file__) and seal['cache_manifest_sha256']==sha(cache/'manifest.json')
    assert seal['fit_ids']==sorted(r['image'] for r in rows if r['role']=='fit') and seal['cal_ids']==sorted(r['image'] for r in rows if r['role']=='cal')
    assert set(seal['output_sha256'])=={'scales.json','fit_loo.json','thresholds.json','cal_loo.json','normal_profiles.json','baseline_parity.json'}
    for f,h in seal['output_sha256'].items():assert sha(prepared_dir/f)==h
    scale_rows=read(prepared_dir/'scales.json');threshold_rows=read(prepared_dir/'thresholds.json')
    scales={(r['seed'],r['arm']):r for r in scale_rows};thresholds={(r['seed'],r['arm']):r for r in threshold_rows}
    assert len(scale_rows)==len(scales)==6 and set(scales)=={(s,a) for s in p['seeds'] for a in ['region2_16','shifted_region2_16']}
    assert len(threshold_rows)==len(thresholds)==24 and set(thresholds)=={(s,a) for s in p['seeds'] for a in ARMS}
    for name,count,keys in [('fit_loo.json',48,['seed','removed']),('cal_loo.json',144,['seed','arm','removed']),('normal_profiles.json',528,['seed','arm','image']),('baseline_parity.json',6,['seed','arm'])]:
        data=read(prepared_dir/name);assert len(data)==len({tuple(r[k] for k in keys) for r in data})==count
    for (seed,arm),rec in thresholds.items():
        expected=seal['cal_ids']+seal['fit_ids'] if arm.endswith('32') else seal['cal_ids']
        assert rec['cal_ids']==expected and len(rec['fp_per_image'])==len(expected)
    query=[r for r in rows if r['role']=='query'];samples={r['image']:r for r in selection['samples']}
    gate={(r['image'],r['seed']):bool(r['decision']) for r in read(old/'evaluate01/decisions.json') if r['arm']=='map_mean'}
    oldobs={(r['image'],r['seed'],r['arm']):r for r in read(parent/'evaluate01/observations.json') if r['policy']=='meanfp'}
    oldt={(r['seed'],r['arm']):r['threshold'] for r in read(parent/'prepare01/thresholds.json') if r['policy']=='maxq999'}
    oldmetrics={(r['seed'],r['arm']):r for r in read(post/'evaluate01/metrics.json') if r['class_name']=='capsules' and r['mode']=='recalibrated'}
    kernel=module(old/'source/research/course/metrics.py','frozen_pixel_kernel');exact=module(old/'source/scripts/research/run_local_view_fusion.py','frozen_exact').exact_metrics
    gt=[];labels=[];regions=[];identity=[]
    for row in query:
        with np.load(cache/row['file']) as z:shape=tuple(z['original_hw'])
        mask=samples[row['image']]['mask'];labels.append(bool(mask))
        if mask:
            path=source/'data/visa_p1/raw'/mask;assert sha(path)==prepared[mask]['sha256'];g=cv2.imread(str(path),0)>0
        else:g=np.zeros(shape,bool)
        assert g.shape==shape;gt.append(g);cc,n=label(g,np.ones((3,3)));sizes=np.bincount(cc.ravel());boxes=find_objects(cc);rr=[]
        for k in range(1,n+1):
            box=boxes[k-1];rec=dict(image=row['image'],component=k,area=int(sizes[k]),small=bool(sizes[k]*(448/min(shape))**2<=196),bbox_yx=[box[0].start,box[1].start,box[0].stop,box[1].stop]);identity.append(rec);rr.append((rec,box,cc[box]==k))
        regions.append(rr)
    assert sum(labels)==12 and not any(labels[:12]) and all(labels[12:]) and sum(x['small'] for x in identity)==15
    obs=[];components=[];oracle=[];metrics=[];numeric=[];global_checks=[];parity=0
    for si,seed in enumerate(p['seeds']):
        base=base_maps(query,cache,render,si);sc={a:scales[seed,a] for a in ['region2_16','shifted_region2_16']}
        mask_sorts=[np.sort(b['masked'].ravel()) for b,y in zip(base,labels) if not y]
        anchors={'oracle_old':float(np.mean(legacy.fp(mask_sorts,oldt[seed,'mask_s4']))),'oracle_mean':float(np.mean(legacy.fp(mask_sorts,thresholds[seed,'mask16']['threshold'])))}
        raw_result=None
        for arm in ARMS:
            maps=[transform(b,arm,sc) for b in base];lo=min(float(m.min()) for m in maps);hi=max(float(m.max()) for m in maps)
            h1=kernel.PixelHistogram(lo,hi,65536);h2=kernel.PixelHistogram(lo,hi,131072);sub=kernel.PixelHistogram(lo,hi,131072)
            for i,(m,g) in enumerate(zip(maps,gt)):
                h1.add(m,g);h2.add(m,g)
                if i in [0,1,12,13]:sub.add(m,g)
            a=h1.result();b=h2.result();ex=exact([maps[i] for i in [0,1,12,13]],[gt[i] for i in [0,1,12,13]])
            metrics.append(dict(seed=seed,arm=arm,**{k:b[k] for k in PIXEL}))
            errors={k:dict(hist_delta=abs(a[k]-b[k]),subset_exact_delta=abs(sub.result()[k]-ex[k])) for k in PIXEL}
            numeric.append(dict(seed=seed,arm=arm,per_metric=errors,uncertain_metrics=[k for k in PIXEL if max(errors[k].values())>.001]))
            np.savez_compressed(out/f'hist_{seed}_{arm}.npz',positive=h2.positive,negative=h2.negative,region_mass=h2.region_mass,regions=h2.regions,lo=lo,hi=hi)
            if arm in ['mask16','raw16']:
                prev=oldmetrics[seed,'mask_s4' if arm=='mask16' else 'raw_s4'];assert max(abs(b[k]-prev[k]) for k in PIXEL)<=1e-12
            sorts=[np.sort(m.ravel()) for m,y in zip(maps,labels) if not y]
            settings=[('native',thresholds[seed,arm]['threshold'])]
            for mode,alpha in anchors.items():
                cert=legacy.minimum_threshold(sorts,alpha);oracle.append(dict(seed=seed,arm=arm,mode=mode,role='QUERY_NORMAL_ORACLE_NOT_DEPLOYABLE',**cert));settings.append((mode,cert['threshold']))
            if arm=='raw16':raw_result={k:b[k] for k in PIXEL}
            for mode,tau in settings:
                for row,m,y,g,rr,bas in zip(query,maps,labels,gt,regions,base):
                    pred=m>tau;hits=0
                    for rec,box,reg in rr:
                        cov=float(pred[box][reg].mean());hit=cov>=.1
                        if rec['small']:hits+=int(hit)
                        components.append(dict(**rec,seed=seed,arm=arm,mode=mode,coverage=cov,hit=bool(hit),joint=bool(hit and gate[row['image'],seed]),retained_fraction=float(bas['zone'][box][reg].mean())))
                    zone_stats=[]
                    for z in [0,1]:
                        zz=bas['zone']==z;gg=g&zz
                        zone_stats.append(dict(zone=z,pixels=int(zz.sum()),gt_pixels=int(gg.sum()),predicted_pixels=int((pred&zz).sum()),gt_recalled_pixels=int((pred&gg).sum())))
                    o=dict(image=row['image'],seed=seed,arm=arm,mode=mode,threshold=tau,anomaly=y,fp_area=None if y else float(pred.mean()),gt_pixel_recall=float(pred[g].mean()) if y else None,small_hits=hits,fixed_image_gate=gate[row['image'],seed],zone_stats=zone_stats);obs.append(o)
                    if mode=='native' and arm in ['mask16','raw16']:
                        prev=oldobs[row['image'],seed,'mask_s4' if arm=='mask16' else 'raw_s4'];assert hits==prev['small_hits'];assert y or o['fp_area']==prev['fp_area'];parity+=1
            print('EVALUATED',seed,arm,round(time.monotonic()-start,2),flush=True)
            assert time.monotonic()-start+seal['elapsed_seconds']<p['resources']['production_seconds'] and time.monotonic()-start<p['resources']['evaluate_seconds']
        # Constant2 is exact in normal float32 range; still record order/ties,
        # map decisions and rank metrics, never credit it as a method.
        raw=[b['raw'] for b in base];scaled=[(m.astype(np.float64)*2).astype(np.float32) for m in raw]
        H=kernel.PixelHistogram(min(float(m.min()) for m in scaled),max(float(m.max()) for m in scaled),131072)
        ties=0;inversions=0;changes=0
        scaled_sorts=[np.sort(m.ravel()) for m,y in zip(scaled,labels) if not y];raw_tau=thresholds[seed,'raw16']['threshold']
        for m,s,g in zip(raw,scaled,gt):
            H.add(s,g);aa=np.sort(m.ravel());bb=(aa.astype(np.float64)*2).astype(np.float32);ties+=int(((np.diff(bb)==0)&(np.diff(aa)>0)).sum());inversions+=int((np.diff(bb)<0).sum());changes+=int(np.count_nonzero((m>raw_tau)!=(s>float(np.float32(raw_tau)*2))))
        result=H.result();delta={k:abs(result[k]-raw_result[k]) for k in PIXEL};cost_delta=abs(float(np.mean(legacy.fp(scaled_sorts,float(np.float32(raw_tau)*2))))-float(np.mean(legacy.fp([np.sort(m.ravel()) for m,y in zip(raw,labels) if not y],raw_tau))))
        global_checks.append(dict(seed=seed,constant=2.,new_ties=ties,inversions=inversions,prediction_changes=changes,metric_differences=delta,normal_fp_difference=cost_delta,numeric_uncertain=inversions>0 or max([cost_delta,*delta.values()])>1e-6))
    for name,x in [('component_identity.json',identity),('observations.json',obs),('components.json',components),('oracle_thresholds.json',oracle),('metrics.json',metrics),('numeric.json',numeric),('global_scaling.json',global_checks),('summary.json',summary(obs,components,metrics)),('paired.json',paired(obs,components,p))]:save(out/name,x)
    assert len(metrics)==24 and len(oracle)==48 and len(obs)==1728 and parity==144 and not torch.cuda.is_initialized()
    assert time.monotonic()-start+seal['elapsed_seconds']<p['resources']['production_seconds'] and time.monotonic()-start<p['resources']['evaluate_seconds']
    save(out/'receipt.json',dict(status='COMPLETE_EXPOSED_DEVELOPMENT',protocol_sha256=p['_protocol_sha256'],runner_sha256=sha(__file__),prepare_seal_sha256=sha(prepared_dir/'seal.json'),baseline_observation_parity=parity,gt_decodes=12,model_forwards=0,gpu_used=False,elapsed_seconds=time.monotonic()-start,production_seconds=time.monotonic()-start+seal['elapsed_seconds'],output_sha256={f.name:sha(f) for f in out.iterdir()}))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['prepare','evaluate']);ap.add_argument('--protocol',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--prepared',type=Path);a=ap.parse_args();env=setup(a.protocol);a.output.mkdir(parents=True,exist_ok=False)
    try:
        if a.stage=='prepare':prepare(env,a.output)
        else:evaluate(env,a.output,a.prepared)
    except Exception as e:save(a.output/'failure.json',dict(status='ENGINEERING_FAILURE',error=repr(e)));raise
if __name__=='__main__':main()
