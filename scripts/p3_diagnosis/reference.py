"""Source-wise exact nearest-neighbour diagnosis using authenticated old features."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
import sys,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scripts.p3_diagnosis.common import *
from research.course.p3_af import top,render

def nearest_two(q,b,block=128):
    best=[];second=[]
    for start in range(0,len(q),block):
        sim=q[start:start+block]@b.T
        pair=np.partition(sim,-2,axis=1)[:,-2:]
        best.append(np.maximum(0,1-pair.max(1)));second.append(np.maximum(0,1-pair.min(1)))
    return np.concatenate(best),np.concatenate(second)

def source_statistics(d,ordinary_second,source_ids,mask):
    ordered=np.sort(d,axis=0);first=ordered[0];gap=ordered[1]-first
    ordinary=np.partition(np.concatenate([d,ordinary_second]),1,axis=0)[1]-first
    ties=(np.abs(d-first[None])<=1e-6)
    # Fractional tie credit avoids assigning every numeric tie to the first source.
    share=(ties[:,mask]/ties[:,mask].sum(0)).mean(1) if mask.any() else np.zeros(4)
    return dict(patches=int(mask.sum()),d1_mean=float(first[mask].mean()),gap_mean=float(gap[mask].mean()),gap_median=float(np.median(gap[mask])),gap_p95=float(np.quantile(gap[mask],.95)),ordinary_gap_mean=float(ordinary[mask].mean()),source_excess_mean=float((gap-ordinary)[mask].mean()),relative_gap_median=float(np.median(gap[mask]/np.maximum(first[mask],1e-6))),tie_fraction=float((ties[:,mask].sum(0)>1).mean()),dominant_source_share=float(share.max()),**{f'source_{j}_share':float(share[j]) for j in range(4)})

def main(cache,anchor,evaluation,out):
    start=time.time();plan=verify_plan();assert not out.exists();out.mkdir(parents=True)
    manifest=read(ENTRY/'evidence/crop6_v1/assets/manifest.json');input_hashes={};rows=[];loro=[];parity=[];bootstrap=[];source_audit=[]
    gs=read(ENTRY/'evidence/crop6_v1/evaluationinput_seal.json')['artifacts']
    for n in ['index.json','masks.npz']:assert sha(evaluation/n)==gs['evaluation/'+n]
    gidx=read(evaluation/'index.json');gloc={(r['image'],r['condition']):i for i,r in enumerate(gidx)};masks=np.load(evaluation/'masks.npz')['masks']
    def authenticated(p,field='sha256'):
        meta=read(p.with_suffix('.json'));digest=sha(p);assert digest==meta[field],p
        input_hashes[str(p)]=digest;input_hashes[str(p.with_suffix('.json'))]=sha(p.with_suffix('.json'));return meta
    for cls in plan['reference_classes']:
        spec=manifest['classes'][cls];selected=plan['reference_diagnostic_test_ids'][cls]
        images=spec['normal_fit']+spec['normal_threshold']+selected
        assert len(images)==116 and len(set(images))==116
        query=[];keep=[]
        for image in images:
            p=cache/'features'/f'{key(image+"|clean|448|0|None")}.npz';meta=authenticated(p)
            assert meta['image']==image and meta['condition']=='clean' and meta['size']==448 and meta['angle']==0 and meta['synthetic_spec'] is None
            with np.load(p) as z:f=z['features'];k=z['keep'].astype(bool).ravel()
            assert f.shape==(1024,384) and k.shape==(1024,)
            query.append(f/np.linalg.norm(f,axis=1,keepdims=True));keep.append(k)
        # Fixed normal-only bootstrap; no re-fitting and no selected deployment tau.
        samples=np.random.default_rng(20261024).integers(0,50,(2000,50));decisions=[];probabilities=[]
        for seed in (17,29,43):
            bp=cache/'banks'/cls/f'{seed}.npz';meta=authenticated(bp);refs=spec['references'][str(seed)];assert meta['references']==refs
            with np.load(bp) as z:bank=z['bank']
            assert bank.shape==(32768,384)
            # Verify reference source order and eight rotations against separate caches.
            for j,image in enumerate(refs):
                feats=[]
                for angle in range(0,360,45):
                    fp=cache/'features'/f'{key(image+"|clean|448|"+str(angle)+"|None")}.npz';fm=authenticated(fp)
                    assert fm['image']==image and fm['angle']==angle and fm['size']==448
                    with np.load(fp) as z:f=z['features']
                    feats.append(f/np.linalg.norm(f,axis=1,keepdims=True))
                error=float(np.max(np.abs(np.concatenate(feats)-bank[j*8192:(j+1)*8192])))
                assert error<2e-5
                source_audit.append(dict(class_name=cls,seed=seed,source=j,image=image,angles=8,bank_items=8192,source_reconstruction_max_error=error))
            matrices=[];seconds=[]
            for j in range(4):
                ds=[];ds2=[]
                for i,q in enumerate(query):
                    # Background query tokens remain zero as in the frozen AD path.
                    d=np.zeros(1024,np.float32);d2=d.copy();a,b=nearest_two(q[keep[i]],bank[j*8192:(j+1)*8192]);d[keep[i]]=a;d2[keep[i]]=b;ds.append(d);ds2.append(d2)
                    assert time.time()-start<1800,'CPU_WALL_CAP_1800'
                matrices.append(ds);seconds.append(ds2)
                print('reference',cls,seed,'source',j,'elapsed',round(time.time()-start),flush=True)
            distances=np.asarray(matrices);second=np.asarray(seconds)
            np.savez(out/f'{cls}_s{seed}_distances.npz',source_distances=distances,source_second_distances=second,keep=np.asarray(keep),images=np.asarray(images),references=np.asarray(refs))
            for i,image in enumerate(images):
                role='normal_fit' if i<50 else 'normal_threshold' if i<100 else 'diagnostic_test'
                rawp=cache/'raw'/str(seed)/cls/f'{key(image+"|clean")}.npz';rm=authenticated(rawp)
                assert rm['image']==image and rm['seed']==seed and rm['condition']=='clean'
                with np.load(rawp) as z:old=z['AD']
                native=distances[:,i].min(0).reshape(32,32);error=float(np.max(np.abs(native-old)))
                assert error<2e-5,(cls,seed,image,error)
                parity.append(dict(class_name=cls,seed=seed,image=image,max_abs_error=error))
                strata={'foreground':keep[i]}
                if i>=100:
                    gt=masks[gloc[image,'clean']].astype(bool);occ=gt.reshape(32,14,32,14).mean((1,3)).ravel()
                    strata={'normal_foreground':keep[i]&(occ==0),'defect_foreground':keep[i]&(occ>0)}
                    source_audit.append(dict(class_name=cls,seed=seed,image=image,gt_pixels448=int(gt.sum()),defect_patches=int((occ>0).sum()),masked_out_defect_patches=int(((occ>0)&~keep[i]).sum())))
                for name,mask in strata.items():
                    if mask.any():rows.append(dict(class_name=cls,seed=seed,image=image,role=role,stratum=name,**source_statistics(distances[:,i],second[:,i],refs,mask)))
                if i<50:
                    base=top(native)
                    for j in range(4):
                        removed=np.delete(distances[:,i],j,axis=0).min(0).reshape(32,32)
                        loro.append(dict(class_name=cls,seed=seed,image=image,removed_source=refs[j],baseline_native_top=base,removed_native_top=top(removed),delta=top(removed)-base))
            folder=anchor/'groups'/f'{cls}_s{seed}';oldseal=read(folder/'score_receipt.json');assert sha(folder/'scores.json')==oldseal['artifacts']['scores.json']
            sc=read(folder/'scores.json');assert [r['image'] for r in sc[:100]]==images[:100]
            pp=read(folder/'parameters.json');v=np.array([r['scores']['W_same_readout'] for r in sc[:100]]);tau=pp['arms']['W_same_readout']['threshold'];assert np.sort(v[50:])[48]==tau
            boots=np.sort(v[50:][samples],axis=1)[:,48];p=(v[:50,None]>boots).mean(1);probabilities.append(p);decisions.append(v[:50]>tau)
            normalized=(v[:50]-tau)/np.subtract(*np.quantile(v[:50],[.75,.25]))
            bootstrap.append(dict(class_name=cls,seed=seed,original_fit_exceed=int((v[:50]>tau).sum()),bootstrap_expected_fit_exceed=float(p.sum()),bootstrap_decision_instability=float((2*p*(1-p)).mean()),margin_median_fit_iqr=float(np.median(normalized)),threshold_width_fit_iqr=float(np.ptp(np.quantile(boots,[.025,.975]))/np.subtract(*np.quantile(v[:50],[.75,.25])))))
        d=np.asarray(decisions);p=np.asarray(probabilities)
        save(out/f'{cls}_calibration.json',dict(normal_fit_images=images[:50],frozen_decisions=d.tolist(),bootstrap_NG_probability=p.tolist(),between_bank_pairwise_disagreement=float(np.mean([np.mean(d[a]!=d[b]) for a,b in [(0,1),(0,2),(1,2)]])),within_bank_bootstrap_instability=float(np.mean(2*p*(1-p))),warning='Descriptive sensitivity on normal fit; bank-specific original fit scales fixed; no variance attribution, no independent validation, no bootstrap-best threshold'))
    csvwrite(out/'patch_summary.csv',rows);csvwrite(out/'leave_one_source_out.csv',loro);csvwrite(out/'native_parity.csv',parity);csvwrite(out/'calibration_bootstrap.csv',bootstrap);save(out/'reference_source_audit.json',source_audit);save(out/'input_hashes.json',input_hashes)
    receipt(out,status='COMPLETE',classes=plan['reference_classes'],normal_images_per_class=100,diagnostic_test_images_per_class=16,source_banks=24,native_parity_checks=len(parity),native_parity_max_error=max(x['max_abs_error'] for x in parity),model_forward_calls=0,gpu_used=False,elapsed_seconds=time.time()-start,limitations=['Frozen whole448 features, not moving crop token caches','Only two already-exposed development classes; 8 hash-selected abnormal and8 normal test images each','No new candidate inference, calibration or effectiveness score; ordinary-top2 is a diagnostic gap control','Source gaps and removal sensitivity are descriptive; normal changes cannot establish anomaly benefit'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['cache','anchor','evaluation','out']:p.add_argument('--'+n,type=Path,required=True)
    main(**vars(p.parse_args()))
