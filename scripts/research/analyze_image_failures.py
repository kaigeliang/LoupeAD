"""Complete per-image descriptive audit of frozen BNM baseline failures.

No model loading, no training, no NN search, no fitted test thresholds. Query
GT is used only for post-hoc measurements/illustrations. Every normal source
remains in the analysis. All readout definitions are fixed before execution.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, label as components


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    with Path(p).open('x') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write('\n')


def top_ids(values):
    return np.argsort(-np.asarray(values).ravel(), kind='stable')[:max(1, values.size // 100)]


def native_map(grid, hw):
    return gaussian_filter(cv2.resize(grid, (int(hw[1]), int(hw[0])), interpolation=cv2.INTER_LINEAR), sigma=4)


def csv_out(path, rows):
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def fit_image(array, size=(310, 208)):
    image = Image.fromarray(array)
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', size, (242, 242, 242))
    canvas.paste(image, ((size[0]-image.width)//2, (size[1]-image.height)//2))
    return canvas


def mark_gt(rgb, mask):
    out = rgb.copy()
    if mask.any():
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 45, 45), max(2, int(max(rgb.shape[:2])/500)))
    return out


def overlay(rgb, values, vmax):
    color = cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(values / vmax, 0, 1) * 255), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return np.uint8(.35 * rgb + .65 * color)


def run(protocol_path, output):
    p = read(protocol_path)
    assert p['status'] == 'FROZEN' and p['script_sha256'] == sha(__file__)
    assert str(output) == p['output_root'] and not output.exists()
    source = Path(p['source_run']); data = Path(p['data_root'])
    identities = {}

    def verify(path, expected):
        path = Path(path)
        if str(path) not in identities:
            assert sha(path) == expected, str(path)
            identities[str(path)] = expected

    for n, h in p['parent_sha256'].items():
        verify(source / n, h)
    cohort = read(source/'cohort.json'); manifest = read(source/'predictions/manifest.json')
    # Bind all inherited predictions and all masks before decoding any mask.
    for r in manifest:
        verify(source/'predictions'/r['file'], r['sha256'])
        if r['label']:
            verify(data/r['mask'], r['mask_sha256'])
    for image, meta in cohort['identities'].items():
        verify(data/image, meta['sha256'])
    assert len({r['image'] for r in manifest if r['role']=='query'}) == 128
    output.mkdir(); (output/'atlas').mkdir(); (output/'cases').mkdir(); (output/'arrays').mkdir()
    start = time.monotonic()
    lookup = {(r['image'], r['seed']): r for r in manifest}
    eval_rows = list(csv.DictReader((source/'evaluation/per_image.csv').open()))
    ev = {(r['id'], int(r['seed']), r['arm']): r for r in eval_rows}
    thresholds, cal_rows, calibration = {}, [], []
    classes = p['classes']; seeds = p['seeds']
    for cls in classes:
        images = sorted({r['image'] for r in manifest if r['class_name']==cls and r['role']=='cal'})
        assert len(images)==20
        for seed in seeds:
            scores=[]
            for image in images:
                with np.load(source/'predictions'/lookup[image,seed]['file']) as z:
                    scores.append(float(z['image_scores'][0]))
            threshold=float(np.quantile(scores,.95,method='linear')); thresholds[cls,seed]=threshold
            order=np.argsort(scores,kind='stable')
            loo=[float(np.quantile(np.delete(scores,i),.95,method='linear')) for i in range(20)]
            calibration.append(dict(class_name=cls,seed=seed,threshold=threshold,
                second_largest_id=images[order[-2]], largest_id=images[order[-1]],
                second_largest_score=scores[order[-2]],largest_score=scores[order[-1]],
                leave_one_out_min=min(loo),leave_one_out_max=max(loo),
                note='Descriptive sensitivity only; original threshold retained'))
            cal_rows.extend(dict(class_name=cls,seed=seed,id=image,score=score,threshold=threshold,
                                 leave_this_out_threshold=loo[i]) for i,(image,score) in enumerate(zip(images,scores)))
    query_ids=sorted({r['image'] for r in manifest if r['role']=='query'})
    normal_scores={(cls,seed):np.array([float(ev[i,seed,'official']['image_score']) for i in query_ids
                    if lookup[i,seed]['class_name']==cls and lookup[i,seed]['label']==0]) for cls in classes for seed in seeds}
    detailed=[]; cases=[]; pairs=[]; gallery_rows={}; arrays_manifest=[]; max_parity=0.
    for number,image in enumerate(query_ids):
        assert time.monotonic()-start < p['cpu_seconds'], 'CPU_BUDGET'
        row=lookup[image,0]; cls=row['class_name']; truth=int(row['label'])
        rgb=np.asarray(Image.open(data/image).convert('RGB')); hw=rgb.shape[:2]
        mask=np.asarray(Image.open(data/row['mask']).convert('L'))>0 if truth else np.zeros(hw,dtype=bool)
        assert mask.shape==hw and (mask.any() if truth else not mask.any())
        grids=[]; keeps=[]; scores=[]; top_sets=[]; native_stats=[]; tiles=[]
        vmax=1.5*max(thresholds[cls,s] for s in seeds)
        tiles.append(fit_image(mark_gt(rgb,mask)))
        case_key=f'{cls}_{"A" if truth else "N"}_{Path(image).stem}'
        evidence={}
        for seed in seeds:
            r=lookup[image,seed]
            with np.load(source/'predictions'/r['file']) as z:
                grid=z['grid_scores'][0].copy(); keep=z['keep'].reshape(grid.shape).copy(); score=float(z['image_scores'][0])
                assert tuple(z['native_hw'])==hw and tuple(z['grid_hw'])==grid.shape
            ids=top_ids(grid); recompute=float(grid.ravel()[ids].mean()); max_parity=max(max_parity,abs(recompute-score))
            assert abs(recompute-score)<1e-12
            old=ev[image,seed,'official']; threshold=thresholds[cls,seed]
            assert score==float(old['image_score']) and abs(threshold-float(old['image_threshold_cal20_q95_linear']))<1e-12
            assert (score>threshold)==(old['image_alarm']=='True')
            if keeps: assert np.array_equal(keep,keeps[0])
            maps=native_map(grid,hw); fraction=cv2.resize(mask.astype(np.float64),(grid.shape[1],grid.shape[0]),interpolation=cv2.INTER_AREA)
            display_keep=cv2.resize(keep.astype(np.uint8),(hw[1],hw[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
            nongt=display_keep & ~mask; assert nongt.any()
            topmask=np.zeros(grid.size,dtype=np.uint8); topmask[ids]=1; topmask=topmask.reshape(grid.shape)
            boundary=keep & ~cv2.erode(keep.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            _,count=components(topmask,structure=np.ones((3,3),dtype=np.uint8))
            peak=np.unravel_index(np.argmax(maps),maps.shape)
            gt_count=int(mask.sum()); total_gt_mass=float(fraction.sum())
            item=dict(id=image,class_name=cls,label=truth,seed=seed,score=score,threshold=threshold,
                alarm=score>threshold,margin=score-threshold,score_over_threshold=score/threshold,
                normal_scores_below=int(np.sum(normal_scores[cls,seed]<score)), normal_scores_equal=int(np.sum(normal_scores[cls,seed]==score)),normal_controls=32,
                native_height=hw[0],native_width=hw[1],gt_pixels=gt_count,gt_fraction=gt_count/(hw[0]*hw[1]),
                grid_height=grid.shape[0],grid_width=grid.shape[1],topk_cells=len(ids),kept_cells=int(keep.sum()),
                gt_effective_grid_cells=total_gt_mass,gt_max_cell_occupancy=float(fraction.max()),
                gt_displaygrid_mass_kept=None if not truth else float(fraction[keep].sum()/total_gt_mass),
                gt_displaygrid_mass_in_topk=None if not truth else float(fraction[topmask.astype(bool)].sum()/total_gt_mass),
                gt_native_fraction_in_nearest_keep=None if not truth else float(display_keep[mask].mean()),
                topk_gt_intersection_cells=int(np.sum(fraction.ravel()[ids]>0)),
                topk_boundary_fraction=float(boundary.ravel()[ids].mean()),topk_components=count,
                grid_max=float(grid.max()),native_max=float(maps.max()),native_peak_y=int(peak[0]),native_peak_x=int(peak[1]),
                native_peak_in_gt=bool(mask[peak]) if truth else None,
                native_gt_mean=float(maps[mask].mean()) if truth else None,
                native_gt_max=float(maps[mask].max()) if truth else None,
                native_non_gt_fg_q99=float(np.quantile(maps[nongt],.99)),
                cutoff_ties=int(np.sum(grid==grid.ravel()[ids[-1]])),
                official_file=r['file'],official_sha256=r['sha256'])
            detailed.append(item); native_stats.append(item)
            grids.append(grid); keeps.append(keep); scores.append(score); top_sets.append(set(map(int,ids)))
            evidence[f'grid_{seed}']=grid;evidence[f'top_ids_{seed}']=ids
            evidence[f'gt_fraction_{seed}']=fraction;evidence[f'keep_{seed}']=keep
            tile=fit_image(mark_gt(overlay(rgb,maps,vmax),mask)); tiles.append(tile)
        alarms=[score>thresholds[cls,s] for s,score in zip(seeds,scores)]
        failures=[(not a if truth else a) for a in alarms]
        kind=('persistent_FN' if sum(failures)==3 else 'reference_flip_FN' if any(failures) else 'stable_TP') if truth else ('persistent_FP' if sum(failures)==3 else 'reference_flip_FP' if any(failures) else 'stable_TN')
        case=dict(id=image,key=case_key,class_name=cls,label=truth,category=kind,
                  failures=sum(failures),alarm_pattern=''.join('1' if a else '0' for a in alarms),
                  score_min=min(scores),score_max=max(scores),score_range=max(scores)-min(scores),
                  threshold_range=max(thresholds[cls,s] for s in seeds)-min(thresholds[cls,s] for s in seeds),
                  gt_pixels=int(mask.sum()),gt_fraction=int(mask.sum())/(hw[0]*hw[1]),
                  topk_gt_intersections=[r['topk_gt_intersection_cells'] for r in native_stats],
                  normal_scores_below=[r['normal_scores_below'] for r in native_stats],
                  methods_alarm_pattern={arm:''.join('1' if ev[image,s,arm]['image_alarm']=='True' else '0' for s in seeds) for arm in p['arms']})
        for i,j in [(0,1),(0,2),(1,2)]:
            si,sj=scores[i],scores[j]; ti,tj=thresholds[cls,seeds[i]],thresholds[cls,seeds[j]]
            pairs.append(dict(id=image,class_name=cls,label=truth,seed_from=seeds[i],seed_to=seeds[j],
                score_delta=sj-si,threshold_delta=tj-ti,margin_delta=(sj-tj)-(si-ti),
                decision_flip=alarms[i]!=alarms[j],decision_score_i_threshold_i=si>ti,
                decision_score_i_threshold_j=si>tj,decision_score_j_threshold_i=sj>ti,decision_score_j_threshold_j=sj>tj,
                topk_jaccard=len(top_sets[i]&top_sets[j])/len(top_sets[i]|top_sets[j])))
        evidence['native_hw']=np.array(hw); evidence['gt_pixels']=np.array(mask.sum());evidence['scores']=np.array(scores)
        afile=f'arrays/{case_key}.npz';np.savez_compressed(output/afile,**evidence)
        arrays_manifest.append(dict(id=image,file=afile,sha256=sha(output/afile)))
        # One visual row per source. Same class-level, cal-only color range.
        row_image=Image.new('RGB',(1280,265),'white');draw=ImageDraw.Draw(row_image)
        header=f'{case_key}  {kind}  GT={case["gt_fraction"]*100:.3f}%  alarms={case["alarm_pattern"]}'
        draw.text((6,3),header,font=font(14),fill='black')
        for col,tile in enumerate(tiles):
            row_image.paste(tile,(col*320+5,52))
            text='Input / red = GT' if col==0 else f'seed{col-1}: {scores[col-1]:.4f} / {thresholds[cls,col-1]:.4f}  {"NG" if alarms[col-1] else "OK"}'
            draw.text((col*320+5,29),text,font=font(13),fill='black')
        gallery_rows[image]=row_image
        if any(failures):
            # Detail crop is explicitly GT-selected for anomalous diagnostic
            # images, otherwise a normal hotspot selected from saved seed0 map.
            if truth:
                ys,xs=np.where(mask); y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max()
            else:
                yy,xx=native_stats[0]['native_peak_y'],native_stats[0]['native_peak_x']; y0=y1=yy;x0=x1=xx
            side=max(int(max(y1-y0+1,x1-x0+1)*1.8), int(min(hw)*.18))
            cy,cx=(int(y0)+int(y1))//2,(int(x0)+int(x1))//2
            ya,yb=max(0,cy-side//2),min(hw[0],cy+side//2);xa,xb=max(0,cx-side//2),min(hw[1],cx+side//2)
            card=Image.new('RGB',(1280,620),'white');card.paste(row_image,(0,0));dr=ImageDraw.Draw(card)
            dr.text((8,275),'Detail crop: GT-selected for anomaly; seed0 hotspot for normal. Same class color range.',font=font(14),fill='black')
            crop_tiles=[rgb[ya:yb,xa:xb]]+[mark_gt(overlay(rgb,native_map(g,hw),vmax),mask)[ya:yb,xa:xb] for g in grids]
            for c,a in enumerate(crop_tiles): card.paste(fit_image(a,(310,300)),(c*320+5,305))
            file=f'cases/{case_key}.jpg';card.save(output/file,quality=92);case['detail_file']=file
        else: case['detail_file']=None
        cases.append(case)
        if (number+1)%16==0: print(json.dumps(dict(images=number+1,seconds=time.monotonic()-start)),flush=True)
    # Complete atlas: include successful and failed sources, never only errors.
    atlas=[]
    for cls in classes:
        for truth in (0,1):
            selected=[c for c in cases if c['class_name']==cls and c['label']==truth]
            for offset in range(0,32,8):
                canvas=Image.new('RGB',(1280,2180),'white');dr=ImageDraw.Draw(canvas)
                title=f'{cls} {"anomaly" if truth else "normal"} {offset+1}-{offset+8}/32 | official | fixed color max={1.5*max(thresholds[cls,s] for s in seeds):.4f}'
                dr.text((6,6),title,font=font(17),fill='black')
                file=f'atlas/{cls}_{"A" if truth else "N"}_{offset//8+1}.jpg'
                for n,c in enumerate(selected[offset:offset+8]):
                    canvas.paste(gallery_rows[c['id']],(0,45+n*265));c['atlas_file']=file;c['atlas_row']=n+1
                canvas.save(output/file,quality=90)
                atlas.append(dict(file=file,ids=[c['id'] for c in selected[offset:offset+8]],sha256=sha(output/file)))
        cal_ids=sorted({r['id'] for r in cal_rows if r['class_name']==cls})
        canvas=Image.new('RGB',(1280,1450),'white');dr=ImageDraw.Draw(canvas)
        dr.text((8,5),f'{cls}: all 20 calibration normals, scores seeds0/1/2. No GT defects assumed.',font=font(16),fill='black')
        for n,image in enumerate(cal_ids):
            values=[next(r['score'] for r in cal_rows if r['id']==image and r['seed']==s) for s in seeds]
            x=(n%4)*320;y=40+(n//4)*280
            dr.text((x+5,y),Path(image).name+'  '+' / '.join(f'{v:.3f}' for v in values),font=font(13),fill='black')
            canvas.paste(fit_image(np.asarray(Image.open(data/image).convert('RGB'))),(x+5,y+30))
        file=f'atlas/{cls}_calibration.jpg';canvas.save(output/file,quality=90)
        atlas.append(dict(file=file,ids=cal_ids,sha256=sha(output/file)))
    # Normal controls are explicit distributions, not a GT-overlap heuristic.
    for r in detailed:
        controls=[x for x in detailed if x['class_name']==r['class_name'] and x['seed']==r['seed'] and x['label']==0]
        r['native_gt_peak_exceeds_normal_max_count']=None if not r['label'] else sum(r['native_gt_max']>x['native_max'] for x in controls)
    categories={kind:[c['id'] for c in cases if c['category']==kind] for kind in sorted({c['category'] for c in cases})}
    fn=[r for r in detailed if r['label'] and not r['alarm']]
    fp=[r for r in detailed if not r['label'] and r['alarm']]
    summary=dict(status='COMPLETE_POSTHOC_DEVELOPMENT',images=128,normal_images=64,anomaly_images=64,query_records=len(detailed),
        false_negatives=len(fn),false_positives=len(fp),categories=categories,
        fn_above_all_32_query_normals=sum(r['normal_scores_below']==32 for r in fn),
        fn_above_at_least_30_query_normals=sum(r['normal_scores_below']>=30 for r in fn),
        fn_native_gt_peak_above_all_32_normal_maxima=sum(r['native_gt_peak_exceeds_normal_max_count']==32 for r in fn),
        fn_topk_no_gt=sum(r['topk_gt_intersection_cells']==0 for r in fn),
        fn_gt_mean_above_own_fg_nongt_q99=sum(r['native_gt_mean']>r['native_non_gt_fg_q99'] for r in fn),
        max_score_reconstruction_error=max_parity,
        new_encoder_forwards=0,nearest_neighbor_calls=0,training_updates=0,
        limitations=['Descriptive analysis of already exposed two-class development data, not independent confirmation.',
            'Grid GT fraction describes display cells, not ViT receptive fields; native keep and native blurred map use distinct supports.',
            'Delta score minus delta threshold is algebra, not causal attribution; cross-threshold decisions are diagnostics only.',
            'Normal test ranks and normal map maxima are post-hoc controls, never fitted deployment thresholds.',
            'GT crop boxes and overlaps aid diagnosis only; no detector or hyperparameters are selected or fitted.'])
    csv_out(output/'per_record.csv',detailed);csv_out(output/'seed_pairs.csv',pairs);csv_out(output/'calibration.csv',cal_rows)
    save(output/'cases.json',cases);save(output/'calibration_summary.json',calibration);save(output/'summary.json',summary)
    save(output/'atlas_manifest.json',atlas);save(output/'array_manifest.json',arrays_manifest)
    for path,h in identities.items(): assert sha(path)==h,('INPUT_CHANGED',path)
    outputs={str(f.relative_to(output)):sha(f) for f in output.rglob('*') if f.is_file()}
    save(output/'receipt.json',dict(status='COMPLETE',script_sha256=sha(__file__),protocol_sha256=sha(protocol_path),
        input_sha256=identities,output_sha256=outputs,seconds=time.monotonic()-start,
        gt_masks_decoded_unique=64,query_images=128,calibration_images=40,new_encoder_forwards=0,nearest_neighbor_calls=0))


def selftest():
    a=np.array([1.,2.,2.,0.]);assert top_ids(a).tolist()==[1]
    assert len(top_ids(np.zeros(299)))==2
    s0,s1,t0,t1=.3,.2,.31,.1
    assert np.isclose((s1-t1)-(s0-t0),(s1-s0)-(t1-t0))
    gt=np.zeros((8,12));gt[1:3,2:6]=1
    frac=cv2.resize(gt,(3,2),interpolation=cv2.INTER_AREA)
    assert np.isclose(frac.sum(),gt.mean()*6)
    return dict(status='PASS',cases=['stable_ties','full_grid_k','margin_identity','GT_display_area_conservation'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    if a.selftest: print(json.dumps(selftest()))
    else: run(a.protocol,a.output)
