"""CPU-only diagnosis of sealed maps/metadata, with no images, weights or model.

Writes a separate directory. Never modifies or creates a detector prediction,
fits thresholds, rereads GT images, or extends the frozen cohort. All grouping
by labels is explicitly post-hoc descriptive analysis, not method selection.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '6'
import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.special import logsumexp
from scripts.context_mixture import evaluate as ev


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    if not len(a):
        return None
    return dict(n=int(a.size), mean=float(a.mean()), min=float(a.min()),
                p05=float(np.quantile(a, .05)), median=float(np.median(a)),
                p95=float(np.quantile(a, .95)), max=float(a.max()))


def top(a):
    flat = a.ravel()
    n = max(1, int(.01 * flat.size))
    indices = ev.top_indices(a)
    return indices, float(flat[indices].mean())


def boxes(shape):
    h, w = shape
    for i in range(4):
        for j in range(4):
            yield i*h//4, j*w//4, (i+1)*h//4, (j+1)*w//4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sealed-run', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    root, dest = args.sealed_run.resolve(), args.destination.resolve()
    if dest == root or root in dest.parents:
        raise ValueError('Diagnosis output must be outside the sealed run')
    dest.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + 1800
    pins = {'score_seal.json':'2a6f9bb68f3a2fc47781dea29406496e7ef5d6a3867ccdb50391ccf4e475fe1e',
            'evaluation_seal.json':'31cf14a07782df11038d1304d55c6db9fe566f73b63e046aa5c382a684ddf9ca'}
    def sealed_check():
        for name, expected in pins.items():
            assert ev.sha(root/name) == expected, name
            for file, digest in ev.read(root/name)['files'].items():
                assert ev.sha(root/file) == digest, file
    sealed_check()
    maps = ev.read(root/'maps.json')
    rows = ev.read(root/'scores.json')
    image_rows = ev.read(root/'image_evaluation.json')
    im = {(*ev.record_key(r), r['arm']):r for r in image_rows}
    contract = ev.read(root/'contract.json')
    assert len(maps) == 379 and len(rows) == 459
    assert contract['stage'] == 'development_replay'
    assert {s['class_name'] for s in contract['scope']} == {'candle','pcb1','capsule','carpet'}
    scale_checks = []
    for sc in contract['scope']:
        d = ev.read(root/'scales'/f"{sc['dataset']}_{sc['class_name']}.json")
        sources, angles = d['source_ids'], d['angles']
        assert len(sources) == len(angles) == 32
        assert sources == [s for s in sorted(sc['reference']) for _ in range(8)]
        assert angles == list(range(0,360,45))*4
        out = dict(dataset=sc['dataset'], class_name=sc['class_name'])
        for group, field, floors in [('fit', ['variance_raw','variance_stem'], [1/255,1e-6]),
                                      ('lo_fit', None, [1/255,1e-6])]:
            vals = []
            for i, component in enumerate(('raw','stem')):
                x = [r[component+'_mse'] for r in d[group] if r['kept_cells'] > 0]
                fitted = max(float(np.median(x)), floors[i]**2)
                expected = d[field[i]] if field else d['lo_variances'][i]
                assert fitted == expected
                vals.append(dict(component=component, fitted=fitted, floor_active=fitted==floors[i]**2,
                                 region_mse=stats(x)))
            for r in d[group]:
                assert r['selected_source'] != r['query_source']
                assert r['selected_source'] == sources[r['selected_mode']]
            out[group] = vals
        scale_checks.append(out)
    image_diagnostics, region_diagnostics = [], []
    relative_errors = {}
    def error(name, actual, expected):
        actual,expected=np.asarray(actual,dtype=np.float64),np.asarray(expected,dtype=np.float64)
        errors[name]=max(errors.get(name,0.),float(np.abs(actual-expected).max()))
        relative_errors[name]=max(relative_errors.get(name,0.),float((np.abs(actual-expected)/(1+np.abs(expected))).max()))
    errors = dict(log_prior=0., log_posterior=0., kl=0., free_energy=0.,
                  regional_R_expected_E=0., regional_C_const=0., M_R_plus_C=0.,
                  M_rendered_score=0., R_rendered_score=0., M_score_vs_R_score_plus_C_at_same_top1=0.)
    for index, entry in enumerate(maps):
        assert time.monotonic() < deadline
        key = ev.record_key(entry)
        mainrow, ad = im[(*key,'ContextMixture')], im[(*key,'AD_official')]
        for n,h in [(entry['path'],entry['sha256']),
                    (entry['diagnostics_path'],entry['diagnostics_sha256'])]:
            assert ev.sha(root/n) == h, n
        diag = ev.read(root/entry['diagnostics_path'])
        with np.load(root/entry['path'],allow_pickle=False) as z:
            m,r,c=z['ContextMixture'],z['R'],z['C']
            lp,lw,dist=z['log_prior'],z['log_posterior'],z['context_distances']
            fk=cv2.resize(z['keep_grid'].astype(np.uint8),(m.shape[1],m.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
            assert m.shape == (7*z['keep_grid'].shape[0],7*z['keep_grid'].shape[1])
            errors['M_R_plus_C']=max(errors['M_R_plus_C'],float(np.max(np.abs(m-r-c))))
            e_lp=-dist/.05; e_lp-=logsumexp(e_lp,axis=1,keepdims=True)
            errors['log_prior']=max(errors['log_prior'],float(np.abs(lp-e_lp).max()))
            for b,(y0,x0,y1,x1) in enumerate(boxes(m.shape)):
                d=diag['posterior'][b];E=np.array(d['E']);prior=np.exp(lp[b]);w=np.exp(lw[b])
                shift=E-float(E.min())
                stable_lse=logsumexp(lp[b]-shift)
                e_lw=lp[b]-shift-stable_lse
                kl=float(np.sum(w*(lw[b]-lp[b])));F=float(E.min()-stable_lse)
                expected=float(np.sum(w*E));sl=np.s_[y0:y1,x0:x1]
                error('log_posterior',lw[b],e_lw)
                error('kl',kl,d['KL'])
                error('free_energy',F,d['F'])
                error('regional_R_expected_E',float(r[sl].mean()),expected)
                errors['regional_C_const']=max(errors['regional_C_const'],float(np.abs(c[sl]-kl).max()))
                j,k,t=int(np.argmax(prior)),int(np.argmax(w)),int(np.argmin(E))
                region_diagnostics.append(dict(dataset=key[0],class_name=key[1],image=key[2],label=mainrow['label'],region=b,
                    prior_mode=j,posterior_mode=k,detail_min_mode=t,
                    prior_source=diag['source_ids'][j],prior_angle=diag['angles'][j],
                    posterior_source=diag['source_ids'][k],posterior_angle=diag['angles'][k],
                    prior_vs_min_agree=j==t,posterior_vs_prior_agree=k==j,
                    prior_E=float(E[j]),minimum_E=float(E[t]),prior_energy_regret=float(E[j]-E[t]),
                    prior_energy_regret_ratio=float((E[j]-E[t])/E[t]) if E[t]>0 else None,
                    posterior_expected_E=expected,prior_expected_E=float(np.sum(prior*E)),KL=kl,
                    prior_effective_modes=float(np.exp(-np.sum(prior*lp[b]))),
                    posterior_effective_modes=float(np.exp(-np.sum(w*lw[b]))),
                    foreground_fraction=float(fk[sl].mean())))
            # Replaying the frozen postprocessing only: no raw inputs, model or new arm.
            rendered_r=ev.postprocess(r,z['keep_grid'],z['original_hw'])
            rendered_c=ev.postprocess(c,z['keep_grid'],z['original_hw'])
            rendered_m=ev.postprocess(m,z['keep_grid'],z['original_hw'])
            errors['rendered_M_R_plus_C']=max(errors.get('rendered_M_R_plus_C',0.),float(np.abs(rendered_m-rendered_r-rendered_c).max()))
            idx,score=top(rendered_m);_,rscore=top(rendered_r)
            cpart=float(rendered_c.ravel()[idx].mean());rpart=float(rendered_r.ravel()[idx].mean())
            errors['M_rendered_score']=max(errors['M_rendered_score'],abs(score-mainrow['score']))
            errors['R_rendered_score']=max(errors['R_rendered_score'],abs(rscore-im[(*key,'ResidualOnly')]['score']))
            errors['M_score_vs_R_score_plus_C_at_same_top1']=max(errors['M_score_vs_R_score_plus_C_at_same_top1'],abs(score-rpart-cpart))
            kept=r[fk];outside=r[~fk]
            selected=region_diagnostics[-16:]
            cm=im[(*key,'ContextMixture')]['map_diagnostics']
            record=dict(dataset=key[0],class_name=key[1],image=key[2],label=mainrow['label'],pred=mainrow['pred'],official_pred=ad['pred'],
                score=score,threshold=mainrow['threshold'],score_over_threshold=score/mainrow['threshold'] if mainrow['threshold'] else None,
                KL_top1_contribution=cpart/score if score else None,R_only_score=rscore,
                native_keep_fraction=float(fk.mean()),native_R_foreground_mean=float(kept.mean()) if kept.size else None,
                native_R_outside_keep_mean=float(outside.mean()) if outside.size else None,
                native_R_outside_keep_energy_fraction=float(outside.sum()/r.sum()) if r.sum() else None,
                native_M_uniform_relative_L1=float(np.abs(m[fk]-z['UniformMixture'][fk]).mean()/float(np.abs(m[fk]).mean())) if fk.any() and np.abs(m[fk]).mean()>0 else None,
                unique_posterior_modes=len({d['posterior_mode'] for d in selected}),
                M_peak_in_GT=cm['peak_gt_any'],M_top1_GT_fraction=cm['top1_gt_fraction'],GT_peak=cm['gt_peak'])
            image_diagnostics.append(record)
        if index%50==0:print('CACHE_DIAG',index+1,'/379',flush=True)
    # These are summaries of existing sealed scores, never candidate rethresholding.
    class_summaries=[]
    for sc in contract['scope']:
        ds,cl=sc['dataset'],sc['class_name'];group=[r for r in image_diagnostics if r['dataset']==ds and r['class_name']==cl]
        out=dict(dataset=ds,class_name=cl,groups={})
        for label,name in [(0,'test_normal'),(1,'test_anomaly')]:
            g=[r for r in group if r['label']==label];rg=[r for r in region_diagnostics if r['dataset']==ds and r['class_name']==cl and r['label']==label]
            keys=['score','score_over_threshold','KL_top1_contribution','native_keep_fraction','native_R_foreground_mean','native_R_outside_keep_mean','native_R_outside_keep_energy_fraction','native_M_uniform_relative_L1','unique_posterior_modes']
            values={k:stats([r[k] for r in g if r[k] is not None]) for k in keys}
            values['regions']={k:stats([r[k] for r in rg if r[k] is not None]) for k in ['prior_energy_regret_ratio','prior_effective_modes','posterior_effective_modes','posterior_expected_E','prior_expected_E','KL','foreground_fraction']}
            values['prior_vs_min_agreement']=float(np.mean([r['prior_vs_min_agree'] for r in rg]))
            values['posterior_vs_prior_agreement']=float(np.mean([r['posterior_vs_prior_agree'] for r in rg]))
            out['groups'][name]=values
        cal=[r['scores']['ContextMixture'] for r in rows if r['dataset']==ds and r['class_name']==cl and r['role']=='calibration']
        out['calibration_score']=stats(cal)
        out['threshold']=group[0]['threshold']
        anomalies=[r for r in group if r['label']==1]
        out['anomalies_below_calibration_median']=int(sum(r['score']<np.median(cal) for r in anomalies))
        out['anomalies_below_calibration_minimum']=sum(r['score']<min(cal) for r in anomalies)
        out['arms']=[]
        for arm in ev.ARMS:
            rs=[r for r in image_rows if r['dataset']==ds and r['class_name']==cl and r['arm']==arm]
            an=[r for r in rs if r['label']==1];fn=[r for r in an if not r['pred']]
            out['arms'].append(dict(arm=arm,**ev.image_metrics(rs),anomaly_M_peak_in_GT=sum(r['map_diagnostics']['peak_gt_any'] for r in an),
                anomaly_top1_intersects_GT=sum(r['map_diagnostics']['top1_gt_intersection'] for r in an),
                FN_with_M_peak_in_GT=sum(r['map_diagnostics']['peak_gt_any'] for r in fn),
                FN_with_GT_peak_above_image_tau=sum(r['map_diagnostics']['gt_peak']>r['threshold'] for r in fn)))
        class_summaries.append(out)
    assert len(region_diagnostics)==6064
    for n,v in relative_errors.items():assert v<1e-8,(n,v)
    assert errors['M_rendered_score']<1e-8 and errors['R_rendered_score']<1e-8
    sealed_check()
    ev.save(dest/'cache_diagnosis.json',dict(status='COMPLETE_CPU_CACHE_DIAGNOSIS',posthoc=True,
        source_sha256=ev.sha(__file__),input_seals=pins,test_images=379,test_normal=251,test_anomaly=128,
        sealed_calibration_score_rows=80,native_maps_rehashed=379,diagnostic_files_rehashed=379,
        weights_opened=0,RGB_images_decoded=0,GT_images_decoded=0,model_forwards=0,GPU_calls=0,
        new_detector_arms=0,threshold_changes=0,max_replay_errors=errors,normalized_errors=relative_errors,normalized_error_definition='abs(actual-expected)/(1+abs(expected)); posthoc replay diagnostics, not a replacement numerical qualification gate',scale_checks=scale_checks,
        class_summaries=class_summaries,image_diagnostics=image_diagnostics,region_diagnostics=region_diagnostics,
        inference_limitations=['No per-mode per-cell e or raw/stem tensors were saved; no raw-vs-stem attribution or oracle spatial rerouting is identifiable.',
          'Minimum regional low-level E is not ground-truth mode correspondence; disagreement is not a mode-selection error rate.',
          'Outside-keep is the complement of the official PCA keep, not semantic background. Residual mass there does not prove it drives selection; mode-independent offsets cancel in softmax.',
          'GT-peak above image tau is evidence dilution diagnosis, not a new max-based detector result.'],
        elapsed_seconds=time.monotonic()-started,seconds_cap=1800,CPU_threads=6))
    print('COMPLETE_CPU_CACHE_DIAGNOSIS',round(time.monotonic()-started,2),errors,flush=True)


if __name__=='__main__':
    main()
