"""Posthoc CPU decomposition; reads sealed arrays only, never invokes a model."""
import argparse
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def score(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    return float(np.sort(a)[-max(1, int(.01 * a.size)):].mean())


def top(a):
    return np.argsort(-a.ravel(), kind='stable')[:max(1, int(.01 * a.size))]


def project(d, m, angle, mode):
    if angle == 0:
        return d.copy(), m.copy()
    gh, gw = d.shape
    h, w = gh * 14, gw * 14
    affine = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
    inv = cv2.invertAffineTransform(affine)
    yy, xx = np.indices((gh, gw), dtype=np.float64)
    x, y = xx*14+6.5, yy*14+6.5
    sx = ((inv[0,0]*x+inv[0,1]*y+inv[0,2])-6.5)/14
    sy = ((inv[1,0]*x+inv[1,1]*y+inv[1,2])-6.5)/14
    interp = cv2.INTER_NEAREST if mode == 'nearest_distance' else cv2.INTER_LINEAR
    pd = cv2.remap(d, sx.astype('float32'), sy.astype('float32'), interp,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if mode == 'center_mask':
        pm = cv2.remap(m.astype('uint8'), sx.astype('float32'), sy.astype('float32'),
                       cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).astype(bool)
    else:
        pixels = np.repeat(np.repeat(m.astype('uint8'), 14, 0), 14, 1)
        pm = cv2.warpAffine(pixels, affine, (w,h), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT)
        pm = pm.reshape(gh,14,gw,14).mean((1,3)) >= .5
    return pd, pm


def split(d0, m0, d1, m1, valid, clean_score, observed_score):
    c, o = d0*m0*valid, d1*m1*valid
    f00, f10, f01, f11 = score(c), score(d1*m0*valid), score(d0*m1*valid), score(o)
    a, b = top(c), top(o)
    fixed = float((o.ravel()[a]-c.ravel()[a]).mean())
    reselect = float(o.ravel()[b].mean()-o.ravel()[a].mean())
    out = dict(F00=f00, F10=f10, F01=f01, F11=f11,
               geometry=f00-clean_score, distance=.5*(f10-f00+f11-f01),
               mask=.5*(f01-f00+f11-f10), boundary=observed_score-f11,
               fixed_support_delta=fixed, reselection_gain=reselect,
               support_overlap=float(len(set(a)&set(b))/len(a)))
    assert abs(sum(out[k] for k in ('geometry','distance','mask','boundary'))-
               (observed_score-clean_score)) < 1e-12
    assert abs(fixed+reselect-(f11-f00)) < 1e-12
    assert reselect > -1e-12 and out['boundary'] > -1e-12
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    assert not args.out.exists(), 'Use a new output directory; never overwrite evidence'
    p = json.loads(args.protocol.read_text())
    pins = p['input_sha256']
    for name in ('predictions.json','thresholds.json','prediction_seal.json'):
        assert sha(args.run/name) == pins['results/'+name], name
    assert sha(args.rows) == pins['results/evaluation/per_image.csv.gz']
    records = json.loads((args.run/'predictions.json').read_text())
    rows = {(r['id'],r['condition']):r for r in csv.DictReader(gzip.open(args.rows,'rt'))
            if r['arm']=='official'}
    assert len(rows) == 896
    arrays, inputs, max_replay = {}, [], 0.
    for r in records:
        if r['role'] != 'query':
            continue
        f = args.run/r['file']
        assert sha(f) == r['sha256'], str(f)
        with np.load(f, allow_pickle=False) as z:
            d = z['views'][0,0].astype('float64')
            m = z['keep'].reshape(d.shape).astype(bool)
        mf = args.run/'evaluation/masks'/f.name
        with np.load(mf, allow_pickle=False) as z:
            gt = z['gt_fraction'].reshape(d.shape).astype('float64')
            vf = z['valid_fraction'].reshape(d.shape).astype('float64')
        key = r['id'],r['condition']
        row = rows[key]
        observed = d*m
        err = abs(score(observed)-float(row['score']))
        assert err < 1e-12
        max_replay = max(max_replay, err)
        peak = int(row['peak'])
        assert int(observed.argmax()) == peak
        assert abs(gt.ravel()[peak]-float(row['gt_fraction'])) < 1e-12
        assert abs(vf.ravel()[peak]-float(row['peak_valid_fraction'])) < 1e-12
        assert abs(gt.sum()*196-int(row['visible_GT_pixels'])) < 1e-7
        inds = ast.literal_eval(row['top_indices'])
        assert np.array_equal(top(observed), inds)
        assert np.allclose(gt.ravel()[inds], ast.literal_eval(row['top_gt_fraction']), atol=0, rtol=0)
        assert np.allclose(vf.ravel()[inds], ast.literal_eval(row['top_valid_fraction']), atol=0, rtol=0)
        if row['label']=='0':
            assert not gt.any()
        arrays[key] = d,m,gt,vf
        inputs.append(dict(id=r['id'],condition=r['condition'],map_file=r['file'],
                           map_sha256=r['sha256'],mask_file=str(mf.relative_to(args.run)),mask_sha256=sha(mf)))
    output, events = [], []
    angles = {'rotate_plus':12, 'rotate_minus':-12, 'combined':12}
    for (sid,condition), row in rows.items():
        if condition == 'clean':
            continue
        clean = rows[sid,'clean']
        d0,m0,g0,v0 = arrays[sid,'clean']
        d,m,gt,vf = arrays[sid,condition]
        v = vf==1
        s0,s1,tau = float(clean['score']),float(row['score']),float(row['threshold'])
        label = int(row['label'])
        old_correct, correct = (s0>tau)==bool(label), (s1>tau)==bool(label)
        event = ('new_FN' if label else 'new_FP') if old_correct and not correct else 'other'
        r = dict(id=sid,condition=condition,label=label,event=event,threshold=tau,
                 clean_score=s0,observed_score=s1,clean_margin=s0-tau,observed_margin=s1-tau,
                 raw_score=score(d),valid_raw_score=score(d*v),max_kept=float((d*m).max()),
                 clean_max_kept=float((d0*m0).max()),max_raw=float(d.max()),
                 above_threshold_kept=int(((d*m)>tau).sum()),
                 topk=len(top(d)),keep_clean=int(m0.sum()),keep_observed=int(m.sum()),
                 topk_invalid=int((vf.ravel()[top(d*m)]<1).sum()),
                 peak_valid=float(vf.ravel()[(d*m).argmax()]),
                 peak_GT=bool(gt.ravel()[(d*m).argmax()]>0),
                 clean_GT_keep_fraction=float((g0*m0).sum()/g0.sum()) if label else None,
                 observed_GT_keep_fraction=float((gt*m).sum()/gt.sum()) if label and gt.sum()>0 else None,
                 GT_max_raw=float(d[gt>0].max()) if gt.any() else None,
                 GT_max_kept=float((d*m)[gt>0].max()) if gt.any() else None,
                 topk_GT_count=int((gt.ravel()[top(d*m)]>0).sum()),
                 clean_topk_GT_count=int((g0.ravel()[top(d0*m0)]>0).sum()))
        for mode in ('primary','nearest_distance','center_mask'):
            pd,pm = project(d0,m0,angles.get(condition,0),mode)
            z = split(pd,pm,d,m,v,s0,s1)
            z['keep_added'] = int((m&~pm&v).sum())
            z['keep_removed'] = int((~m&pm&v).sum())
            z['keep_iou_valid'] = float((m&pm&v).sum()/max(1,((m|pm)&v).sum()))
            # Conditional mask swap, including incomplete-FOV patches, is descriptive only.
            z['observed_with_projected_clean_keep'] = score(d*pm)
            r[mode] = z
        output.append(r)
        if event != 'other':
            events.append(r)
    assert len(output)==768 and len(events)==17
    assert sum(r['event']=='new_FP' for r in events)==9
    assert sum(r['event']=='new_FN' for r in events)==8
    summary = {}
    for group,rr in [('new_FP',[r for r in events if r['label']==0]),
                     ('new_FN',[r for r in events if r['label']==1]),
                     ('all_normal',[r for r in output if r['label']==0]),
                     ('all_anomaly',[r for r in output if r['label']==1])]:
        s = dict(observations=len(rr),sources=len({r['id'] for r in rr}))
        for name,fn in [('official',lambda r:r['observed_score']),
                        ('valid_only',lambda r:r['primary']['F11']),
                        ('projected_clean_mask',lambda r:r['primary']['observed_with_projected_clean_keep']),
                        ('projected_clean_mask_valid',lambda r:r['primary']['F10']),
                        ('raw_no_mask',lambda r:r['raw_score']),
                        ('max_same_threshold_DIAGNOSTIC',lambda r:r['max_kept'])]:
            s[name+'_errors'] = sum((fn(r)>r['threshold'])!=bool(r['label']) for r in rr)
        for mode in ('primary','nearest_distance','center_mask'):
            s[mode+'_mean_components']={k:float(np.mean([r[mode][k] for r in rr]))
                                        for k in ('geometry','distance','mask','boundary','reselection_gain')}
        summary[group] = s
    args.out.mkdir(parents=True)
    for name,value in [('all_pairs.json',output),('new_errors.json',events),('summary.json',summary),
                       ('input_manifest.json',inputs)]:
        (args.out/name).write_text(json.dumps(value,indent=2)+'\n')
    flat = []
    for r in output:
        flat.append({**{k:v for k,v in r.items() if not isinstance(v,dict)},**r['primary']})
    with (args.out/'all_pairs.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    # Cache-only evidence cards: no RGB/GT image decode or new feature extraction.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cards=args.out/'cards';cards.mkdir()
    for i,r in enumerate(events):
        key=r['id'],r['condition']; d,m,gt,vf=arrays[key];d0,m0,g0,_=arrays[r['id'],'clean']
        pd,pm=project(d0,m0,angles.get(r['condition'],0),'primary')
        fig,axs=plt.subplots(2,3,figsize=(12,7))
        vmax=max(float(d0.max()),float(d.max()))
        for ax,arr,title in zip(axs.ravel(),[d0*m0,pd*pm,d*m,m0,pm,m],
                               ['Clean kept distance','Warped clean distance','Observed kept distance',
                                'Clean keep','Warped clean keep','Observed keep + invalid border']):
            ax.imshow(arr,vmin=0,vmax=vmax if 'distance' in title else 1,cmap='magma' if 'distance' in title else 'gray')
            ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
        for ax,gg in [(axs[0,0],g0),(axs[0,2],gt),(axs[1,2],gt)]:
            if gg.any():ax.contour(gg>0,levels=[.5],colors=['lime'],linewidths=.7)
        if (vf<1).any():axs[1,2].contour(vf<1,levels=[.5],colors=['red'],linewidths=.7)
        for ax,arr in [(axs[0,0],d0*m0),(axs[0,1],pd*pm),(axs[0,2],d*m)]:
            yy,xx=np.unravel_index(top(arr),arr.shape);ax.scatter(xx,yy,s=12,marker='+',color='cyan')
        comp=r['primary']
        fig.suptitle(f"{r['event']} {r['id']} | {r['condition']}\n"
                     f"score {r['clean_score']:.5f} -> {r['observed_score']:.5f}, threshold {r['threshold']:.5f}\n"
                     +', '.join(f'{k}={comp[k]:+.5f}' for k in ('geometry','distance','mask','boundary')),fontsize=10)
        fig.tight_layout();fig.savefig(cards/f'{i:02d}.png',dpi=130);plt.close(fig)
    receipt=dict(status='COMPLETE_CPU_SELF_CHECK',model_forwards=0,raw_image_decodes=0,
                 observations=896,paired_nonclean=768,new_error_events=17,map_hashes_verified=len(inputs),
                 max_score_replay_error=max_replay,additive_identity_tolerance=1e-12,
                 script_sha256=sha(__file__),protocol_sha256=sha(args.protocol),
                 limitations=p['limits'],outputs={str(f.relative_to(args.out)):sha(f)
                                                 for f in args.out.rglob('*') if f.is_file()})
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
