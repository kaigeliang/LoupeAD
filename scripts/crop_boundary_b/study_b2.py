"""Frozen normal-only foreground quality study. No models, test images or cropping."""
import argparse, ast, csv, hashlib, json, os, platform, subprocess, time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label, binary_fill_holes, shift

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'research/outputs/p3_crop_boundary_v1'
P = E / 'member_b/b2_protocol.json'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p, d): p.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
def write_csv(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def legacy_functions(plan):
    for rel, h in plan['source_pins'].items(): assert sha(E / rel) == h, rel
    tree = ast.parse((E / 'evidence/crop6_boundary_foreground_v1/chewinggum.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('move', 'locate')]
    assert len(nodes) == 2
    ns = dict(np=np, Image=Image, gaussian_filter=gaussian_filter, label=label, binary_fill_holes=binary_fill_holes)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<pinned legacy geometry>', 'exec'), ns)
    return ns['move'], ns['locate']

def quality(z):
    gray = gaussian_filter(z['rgb'] @ np.array([.299, .587, .114]), 2)
    spread = float(np.quantile(gray, .95) - np.quantile(gray, .05))
    return float(z['contrast'] / spread) if spread > 1 else 0., spread

def photometric(a, factor): return np.clip(np.rint(a.astype(np.float64) * factor), 0, 255).astype(np.uint8)
def coverage(z, clean_mask, delta):
    target = shift(clean_mask.astype(np.uint8), (delta[1], delta[0]), order=0, mode='constant', cval=0, prefilter=False).astype(bool)
    assert target.any()
    x0,y0,x1,y1 = z['box']; cover = []
    for pad in (0,14):
        box = np.zeros_like(target); box[max(0,y0-pad):min(448,y1+pad+1), max(0,x0-pad):min(448,x1+pad+1)] = True
        cover.append(float((box & target).sum() / target.sum()))
    return float((z['mask'] & target).sum()/target.sum()), *cover

def selfcheck(move, locate):
    a = np.zeros((448,448,3), dtype=np.uint8); a[140:250,155:290] = 180
    clean = locate(a); checks = 0
    for factor in (1., .7, 1.3):
        for dx in (-12,0,12):
            for dy in (-8,0,8):
                b, delta = move(photometric(a, factor), dx, dy); z = locate(b)
                assert max(abs(z['center']-clean['center']-delta)) < 1e-6
                assert coverage(z,clean['mask'],delta)[2] == 1
                assert abs(quality(z)[0]-quality(clean)[0]) < .02
                checks += 3
    return checks

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--assets',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--raw-out',type=Path);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    plan=json.loads(P.read_text());move,locate=legacy_functions(plan);checks=selfcheck(move,locate)
    if a.self_test: print(json.dumps({'synthetic_checks':checks,'status':'PASS'}));return
    assert a.assets and a.out and a.raw_out
    # Freeze must be committed before any real new study output.
    assert subprocess.check_output(['git','show','HEAD:'+str(P.relative_to(ROOT))],cwd=ROOT) == P.read_bytes()
    assert not a.out.exists() and not a.raw_out.exists(), 'independent output paths required'
    start=time.monotonic();a.out.mkdir(parents=True);a.raw_out.mkdir(parents=True)
    export=json.loads((E/'evidence/crop6_shift_cpu_preflight_v1/data/export_receipt.json').read_text())
    ids=plan['fit_ids']+plan['validation_ids'];ref_ids={x for v in plan['references'].values() for x in v};allids=sorted(set(ids)|ref_ids)
    assert not set(plan['fit_ids'])&set(plan['validation_ids'])
    images={};base={}
    for im in allids:
        assert '/Normal/' in im and im.startswith('chewinggum/')
        path=a.assets/'rgb'/im;assert sha(path)==export['rgb_sha256']['rgb/'+im],im
        with Image.open(path) as src: images[im]=np.asarray(src.convert('RGB'))
        base[im]=locate(images[im])
    fit=[base[im] for im in plan['fit_ids']];bounds=[.8*min(z['area'] for z in fit),1.2*max(z['area'] for z in fit)]
    absolute_min=.8*min(z['contrast'] for z in fit);relative_min=.8*min(quality(z)[0] for z in fit)
    ref_centers={str(seed):np.median([base[im]['center'] for im in plan['references'][str(seed)]],axis=0) for seed in plan['seeds']}
    params={'area_bounds':bounds,'absolute_contrast_min':absolute_min,'normalized_contrast_min':relative_min,'reference_centers':{k:v.tolist() for k,v in ref_centers.items()},'fit_normal_count':25,'validation_normal_count':25,'unique_reference_normal_count':len(ref_ids),'unique_total_normal_count':len(allids),'no_threshold_or_test_images':True}
    write_json(a.out/'parameters.json',params)
    rows=[];geometry=[];saved={}
    main_cells={(1.,0,0):'clean',(.7,0,0):'dim_070',(1.3,0,0):'bright_130',(1.,12,-8):'shift_12_m8'}
    for subset,subset_ids in [('fit',plan['fit_ids']),('validation',plan['validation_ids'])]:
        for im in subset_ids:
            b=base[im]
            for factor in plan['normal_stress_grid']['brightness']:
                bright=photometric(images[im],factor)
                for dx in plan['normal_stress_grid']['dx']:
                    for dy in plan['normal_stress_grid']['dy']:
                        transformed,delta=move(bright,dx,dy);z=locate(transformed);q,spread=quality(z)
                        assert np.isfinite(q) and z['mask'].any() and (~z['mask']).any()
                        error=float(max(abs(z['center']-b['center']-delta)));support,box,padded=coverage(z,b['mask'],delta)
                        cell=f'b{factor:g}_dx{dx}_dy{dy}';condition=main_cells.get((factor,dx,dy),'stress_only')
                        geom=dict(subset=subset,image=im,cell=cell,condition=condition,brightness=factor,dx=dx,dy=dy,effective_dx=float(delta[0]),effective_dy=float(delta[1]),error=error,center_x=float(z['center'][0]),center_y=float(z['center'][1]),area=float(z['area']),contrast=float(z['contrast']),normalized_contrast=q,intensity_range=spread,touch=bool(z['touch']),support_proxy_recall=support,bbox_proxy_coverage=box,padded_bbox_proxy_coverage=padded)
                        geometry.append(geom)
                        for arm in plan['arms']:
                            reasons=[]
                            if z['touch']:reasons.append('touch')
                            if not bounds[0]<=z['area']<=bounds[1]:reasons.append('area')
                            if arm=='original_absolute_contrast' and z['contrast']<absolute_min:reasons.append('absolute_contrast')
                            if arm=='normalized_contrast' and (spread<=1 or q<relative_min):reasons.append('normalized_contrast_or_range')
                            rejected=bool(reasons)
                            for seed in plan['seeds']:
                                ref=ref_centers[str(seed)];relative_error=float(max(abs((z['center']-ref)-(b['center']-ref)-delta)))
                                rows.append(dict(**geom,seed=seed,arm=arm,reject=rejected,reject_reason=';'.join(reasons),reference_relative_error=relative_error,effective_bbox_proxy_coverage=1. if rejected else padded))
                        if subset=='validation': saved[(im,cell)]=(transformed,z,geom)
            print(json.dumps({'stage':'normal_geometry','subset':subset,'completed_image':im}),flush=True)
    # Reproduce old 50x9 normal geometry before interpreting the new quality study.
    old=list(csv.DictReader((E/'evidence/crop6_boundary_foreground_v1/chewinggum_localization.csv').open()))
    lookup={(g['subset'],g['image'],g['dx'],g['dy']):g for g in geometry if g['brightness']==1.}
    diffs=[]
    for r in old:
        z=lookup[r['subset'],r['image'],int(r['dx']),int(r['dy'])]
        for k in ('error','area','contrast','center_x','center_y'): diffs.append(abs(float(r[k])-z[k]))
        rejected=z['touch'] or not bounds[0]<=z['area']<=bounds[1] or z['contrast']<absolute_min
        assert rejected==(r['reject']=='True')
    assert max(diffs)<1e-10, max(diffs)
    summary=[]
    for subset in ('fit','validation'):
        for arm in plan['arms']:
            for seed in plan['seeds']:
                for cell in sorted({r['cell'] for r in rows}):
                    rr=[r for r in rows if (r['subset'],r['arm'],r['seed'],r['cell'])==(subset,arm,seed,cell)]
                    error95=float(np.quantile([r['error'] for r in rr],.95));rejection=float(np.mean([r['reject'] for r in rr]));mincover=min(r['padded_bbox_proxy_coverage'] for r in rr)
                    summary.append(dict(subset=subset,arm=arm,seed=seed,cell=cell,condition=rr[0]['condition'],n=len(rr),error_p95=error95,error_max=max(r['error'] for r in rr),reject_count=sum(r['reject'] for r in rr),reject_rate=rejection,support_proxy_recall_min=min(r['support_proxy_recall'] for r in rr),bbox_proxy_coverage_min=min(r['bbox_proxy_coverage'] for r in rr),padded_bbox_proxy_coverage_min=mincover,effective_coverage_mean=float(np.mean([r['effective_bbox_proxy_coverage'] for r in rr])),PASS=error95<=1 and rejection<=.05 and mincover>=.99))
    write_csv(a.out/'geometry_by_seed_cell.csv',summary);write_csv(a.raw_out/'normal_geometry.csv',geometry);write_csv(a.raw_out/'normal_quality_rows.csv',rows)
    worst=sorted([g for g in geometry if g['subset']=='validation'],key=lambda g:(-g['error'],g['bbox_proxy_coverage'],g['image'],g['cell']))[:6]
    write_json(a.out/'failure_cases.json',{'worst_center_cases':worst,'rejections':[{'image':r['image'],'subset':r['subset'],'cell':r['cell'],'arm':r['arm'],'reason':r['reject_reason']} for r in rows if r['seed']==17 and r['reject']]})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(6,2,figsize=(9,17))
    for i,g in enumerate(worst):
        _,z,_=saved[g['image'],g['cell']]
        for j,loc in enumerate((base[g['image']],z)):
            axs[i,j].imshow(loc['rgb']);axs[i,j].contour(loc['mask'],levels=[.5],colors=['lime'],linewidths=.6);axs[i,j].plot(*loc['center'],'r+');axs[i,j].axis('off')
            axs[i,j].set_title(Path(g['image']).name+(' clean' if j==0 else '\n'+g['cell']+f" error={g['error']:.3f}px"),fontsize=8)
    fig.suptitle('Normal validation only: worst centroid errors; green is estimated support, not GT')
    fig.tight_layout(rect=[0,0,1,.98]);fig.savefig(a.out/'normal_failure_cases.png',dpi=110);plt.close(fig)
    val=[r for r in summary if r['subset']=='validation' and r['seed']==17]
    gates={arm:{'main_conditions_pass':all(r['PASS'] for r in val if r['arm']==arm and r['condition']!='stress_only'),'all_stress_cells_pass':all(r['PASS'] for r in val if r['arm']==arm),'failed_cells':[r['cell'] for r in val if r['arm']==arm and not r['PASS']]} for arm in plan['arms']}
    receipt={'evidence_id':'CBB-B2-001','evidence_type':'OUR_EXPERIMENT','verification_status':'VERIFIED','status':'COMPLETE_NORMAL_GEOMETRY_ONLY','protocol_sha256':sha(P),'source_sha256':sha(Path(__file__)),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),'synthetic_checks':checks,'old_geometry_rows':len(old),'old_numeric_checks':len(diffs),'old_numeric_abs_max':max(diffs),'unique_transformed_observations':len(geometry),'seed_rows_are_repeated_geometry_not_independent':True,'rule_gates':gates,'elapsed_seconds':time.monotonic()-start,'normal_budget':params,'assets_export_sha256':sha(E/'evidence/crop6_shift_cpu_preflight_v1/data/export_receipt.json'),'python':platform.python_version(),'numpy':np.__version__,'GPU':False,'detection_metrics':'NOT_RUN','limitations':['Normal development data only; no independent confirmation.','Target coverage is transported clean Otsu support, without product GT.','No true crop, encoder or defect masking; geometry pass cannot establish detection effectiveness.','Validation and stress outcomes never used to refit gates.'],'raw_outputs':{str(p.resolve()):sha(p) for p in a.raw_out.iterdir()},'outputs':{p.name:sha(p) for p in a.out.iterdir()}}
    write_json(a.out/'receipt.json',receipt);print(json.dumps({'status':receipt['status'],'gates':gates,'seconds':receipt['elapsed_seconds']}))

if __name__=='__main__': main()
