"""Frozen-map paired decisions and component diagnostics, CPU only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import sys,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.ndimage import label,binary_dilation,binary_erosion
from PIL import Image,ImageDraw
from scripts.p3_diagnosis.common import *
from scripts.moving_crop.geometry_v2 import fuse,canvas_boxes
ARMS=['HiFusion','StaticHi','StaticLo','MovingHi','MovingLo']
CONTROLS=['HiFusion','StaticHi','StaticLo','MovingLo']
def flip(y,a,b):
    if y:return 'rescued_FN' if a and not b else 'lost_TP' if b and not a else 'both_TP' if a else 'both_FN'
    return 'introduced_FP' if a and not b else 'corrected_FP' if b and not a else 'both_FP' if a else 'both_TN'
def region_counts(geo,wh):
    n=np.zeros((448,448),np.uint8)
    if not geo['reasons']:
        for x,y,x1,y1 in canvas_boxes(geo['boxes'],wh):n[y+14:y1-14,x+14:x1-14]+=1
    return n
def main(run,anchor,evaluation,assets,out):
    start=time.time();verify_plan();assert not out.exists();out.mkdir(parents=True)
    seal=read(run/'score_receipt.json')
    assert sha(run/'score_receipt.json')==sha(ENTRY/'moving_v1/run_results/score_receipt.json')
    for n,h in seal['artifacts'].items():assert sha(run/n)==h,n
    gs=read(ENTRY/'evidence/crop6_v1/evaluationinput_seal.json')['artifacts']
    for n in ['index.json','masks.npz']:assert sha(evaluation/n)==gs['evaluation/'+n]
    gidx=read(evaluation/'index.json');gloc={(x['image'],x['condition']):i for i,x in enumerate(gidx)}
    masks=np.load(evaluation/'masks.npz')['masks'];idx=read(run/'index.json');geo=read(run/'geometry.json');sup=np.load(run/'support.npy',mmap_mode='r')
    decision_rows=[];component_rows=[];pair_rows=[];calibration=[];examples=[];summary=[];checks=0
    for seed in (17,29,43):
        old=anchor/'groups'/f'chewinggum_s{seed}';oscore=read(old/'scores.json');op=read(old/'parameters.json');orr=read(old/'score_receipt.json')
        pinned=read(ENTRY/'member_b/server_v2/rebuild_results/rebuild_receipt.json')['groups'][f'chewinggum_s{seed}'];assert sha(old/'score_receipt.json')==pinned
        for n,h in orr['artifacts'].items():assert sha(old/n)==h
        whole=np.load(old/'rawmaps.npy',mmap_mode='r');crop=np.load(run/f'crop_s{seed}.npy',mmap_mode='r');params=read(run/f'parameters_s{seed}.json');scores=read(run/f'scores_s{seed}.json')
        def amap(i,a):
            if a=='HiFusion':return (.5*whole[i,0]/op['scales']['W']['iqr']+.5*whole[i,1]/op['scales']['H']['iqr']).astype(np.float32)
            j=['StaticHi','StaticLo','MovingHi','MovingLo'].index(a);p=params[a]
            return fuse(whole[i,0],crop[i,j],sup[i,j//2],p['whole_iqr'],p['crop_iqr'])
        tau={a:(op['arms'][a] if a=='HiFusion' else params[a])['threshold'] for a in ARMS}
        pt={a:float(np.sort([amap(i,a).max() for i in range(50,100)])[48]) if a=='HiFusion' else params[a]['pixel_threshold'] for a in ARMS}
        vals={a:np.array([r['scores'][a] for r in oscore if True]) if a=='HiFusion' else np.array([r['scores'][a] for r in scores]) for a in ARMS}
        # Conditional normal-threshold uncertainty; shared resampling across arms.
        samples=np.random.default_rng(20261024).integers(0,50,(2000,50))
        for a in ARMS:
            boots=np.sort(vals[a][50:100][samples],axis=1)[:,48]
            fitiqr=float(np.subtract(*np.quantile(vals[a][:50],[.75,.25])))
            calibration.append(dict(seed=seed,arm=a,tau=tau[a],q025=float(np.quantile(boots,.025)),q975=float(np.quantile(boots,.975)),width_over_fit_iqr=float(np.ptp(np.quantile(boots,[.025,.975]))/fitiqr),original_fit_exceed=int((vals[a][:50]>tau[a]).sum()),mean_bootstrap_fit_exceed=float((vals[a][:50,None]>boots).sum(0).mean()),test_metrics_retuned=False))
        for i,r in enumerate(idx):
            if r['group']!='test':continue
            gi=gloc[r['image'],r['condition']];g=masks[gi].astype(bool);y=bool(gidx[gi]['label']);wh=(gidx[gi]['width'],gidx[gi]['height'])
            counts={mode:region_counts(geo[i]['geometry'][j],wh) for j,mode in enumerate(['static','moving'])}
            assert np.array_equal(counts['moving']>0,sup[i,1]);assert np.array_equal(counts['static']>0,sup[i,0]);checks+=2
            labs,n=label(g,np.ones((3,3)));pred={a:bool(vals[a][i]>tau[a]) for a in ARMS};maps={a:amap(i,a) for a in ARMS}
            for a in ARMS:
                aa=maps[a];valid=aa>pt[a]
                decision_rows.append(dict(seed=seed,condition=r['condition'],image=r['image'],label=int(y),arm=a,score=float(vals[a][i]),threshold=tau[a],decision=pred[a],pixel_threshold=pt[a],pixel_TP=int((valid&g).sum()),pixel_FP=int((valid&~g).sum()),gt_pixels=int(g.sum()),e2e_pixel_TP=int((valid&g).sum()) if pred[a] else 0,moving_rejected=bool(geo[i]['geometry'][1]['reasons']),moving_reasons='|'.join(geo[i]['geometry'][1]['reasons'])))
            # Threshold-independent local rank diagnostic: per-image background q95.
            # It is NOT dataset AUPRO and never changes the deployment thresholds.
            local_q={a:np.quantile(maps[a][~g],[.95,.975,.99,.995,.999]) for a in ARMS} if y else {}
            for k in range(1,n+1):
                component=labs==k;area=int(component.sum());yy,xx=np.where(component);edge=(counts['moving']>0)&~binary_erosion(counts['moving']>0,iterations=14)
                for a in ARMS:
                    v=maps[a][component];coverage=float((v>pt[a]).mean())
                    component_rows.append(dict(seed=seed,condition=r['condition'],image=r['image'],component=k,area448=area,size_bin='tiny' if area<=196 else 'small' if area<=784 else 'large',arm=a,decision=pred[a],coverage=coverage,e2e_coverage=coverage if pred[a] else 0,any_hit=bool(coverage>0),background_q95_coverage=float((v>local_q[a][0]).mean()),local_pro5=float(np.trapz(np.r_[0,[(v>q).mean() for q in local_q[a][::-1]]],np.r_[0,.001,.005,.01,.025,.05])/.05),moving_support_fraction=float(sup[i,1][component].mean()),moving_overlap_fraction=float((counts['moving'][component]>=2).mean()),moving_edge14_fraction=float(edge[component].mean()),frame_edge14=bool(xx.min()<14 or yy.min()<14 or xx.max()>=434 or yy.max()>=434)))
            for b in CONTROLS:
                row=dict(seed=seed,condition=r['condition'],image=r['image'],label=int(y),control=b,change=flip(y,pred['MovingHi'],pred[b]),candidate_margin=float(vals['MovingHi'][i]-tau['MovingHi']),control_margin=float(vals[b][i]-tau[b]),moving_rejected=bool(geo[i]['geometry'][1]['reasons']),gt_pixels=int(g.sum()),candidate_gt_coverage=float(((maps['MovingHi']>pt['MovingHi'])&g).sum()/max(1,g.sum())),control_gt_coverage=float(((maps[b]>pt[b])&g).sum()/max(1,g.sum())))
                pair_rows.append(row)
                if b=='StaticHi' and row['change'] in ('lost_TP','rescued_FN','corrected_FP','introduced_FP'):
                    examples.append((row,{a:np.asarray(maps[a]/pt[a],np.float32) for a in ['StaticHi','MovingHi','MovingLo']},g.copy()))
            if i%100==0:print('attribution',seed,i,flush=True)
        for c in ['clean','dim_070','bright_130','shift_12_m8']:
            for b in CONTROLS:
                rr=[x for x in pair_rows if x['seed']==seed and x['condition']==c and x['control']==b]
                summary.append(dict(seed=seed,condition=c,control=b,**{s:sum(x['change']==s for x in rr) for s in ['rescued_FN','lost_TP','corrected_FP','introduced_FP','both_TP','both_FN','both_FP','both_TN']}))
    csvwrite(out/'paired_summary.csv',summary);csvwrite(out/'paired_images.csv',pair_rows);csvwrite(out/'image_metrics.csv',decision_rows);csvwrite(out/'components.csv',component_rows);csvwrite(out/'calibration_bootstrap.csv',calibration)
    # Cover four decision-change types, unique image first, deterministic ordering.
    selected=[];seen=set()
    for change in ['lost_TP','rescued_FN','introduced_FP','corrected_FP']:
        options=sorted([x for x in examples if x[0]['change']==change],key=lambda x:(x[0]['image'],x[0]['condition'],x[0]['seed']))
        for x in options:
            if x[0]['image'] in seen:continue
            selected.append(x);seen.add(x[0]['image'])
            if sum(a[0]['change']==change for a in selected)>=3:break
    from research.outputs.p3_crop_boundary_v1.evidence.crop6_v1.geometry import stress_rgb
    for page in range((len(selected)+2)//3):
        subset=selected[page*3:page*3+3];canvas=Image.new('RGB',(5*224, len(subset)*265),'white');d=ImageDraw.Draw(canvas)
        for row,(meta,maps,g) in enumerate(subset):
            im=Image.open(assets/'rgb'/meta['image']).convert('RGB');rgb=stress_rgb(np.asarray(im),meta['condition']);panels=[Image.fromarray(rgb).resize((224,224)),Image.fromarray((g*255).astype(np.uint8)).convert('RGB').resize((224,224))]
            for a in ['StaticHi','MovingHi','MovingLo']:
                z=np.clip(maps[a]/2,0,1);color=np.stack([z,np.zeros_like(z),1-z],-1);panels.append(Image.fromarray((color*255).astype(np.uint8)).resize((224,224)))
            for col,panel in enumerate(panels):canvas.paste(panel,(224*col,row*265+30))
            d.text((3,row*265),f"{meta['change']} {Path(meta['image']).name} {meta['condition']} s{meta['seed']}",fill='black')
            for col,title in enumerate(['RGB','GT','StaticHi / pixel tau','MovingHi / pixel tau','MovingLo / pixel tau']):d.text((224*col+3,row*265+254),title,fill='black')
        canvas.save(out/f'cases_{page+1}.png')
    save(out/'case_manifest.json',dict(cases=[x[0] for x in selected],color='fixed map/pixel_threshold range 0..2, red at >=2; purple at threshold1; per-arm frozen normal pixel thresholds; no per-image minmax',selection='up to3 unique images per change against StaticHi, lexicographic image/condition/seed',human_review=False))
    receipt(out,status='COMPLETE',image_rows=len(decision_rows),paired_rows=len(pair_rows),component_rows=len(component_rows),support_reconstruction_checks=checks,model_forward_calls=0,gpu_used=False,elapsed_seconds=time.time()-start,limitations=['Post-hoc exposed-development description, no causal attribution','Components and sizes measured on transformed448 GT, not original/native sizes','Local per-image PRO5 uses each image background quantiles; not official dataset AUPRO or a new deployment threshold','Bootstrap conditional on fixed fit and bank, not independent confirmation'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['run','anchor','evaluation','assets','out']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();main(**vars(a))
