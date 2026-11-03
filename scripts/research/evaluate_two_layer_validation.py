"""Post-seal evaluation and complete changed-case evidence for fixed rescue.

GT miss never becomes a background label automatically. Visual review assigns
background/object/ambiguous only after all active display cells are retained.
"""
import argparse,csv,hashlib,json,os,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def require(c,m):
    if not c:raise ValueError(m)
def fit(a,size=(310,240)):
    im=Image.fromarray(a.astype(np.uint8));im.thumbnail(size);out=Image.new('RGB',size,'#f0f1f2');out.paste(im,((size[0]-im.width)//2,(size[1]-im.height)//2));return out

def visual(rgb,grid,gt,vmax,active=None,peak=None):
    h,w=rgb.shape[:2];out=rgb.copy()
    if grid is not None:
        a=cv2.resize(grid,(w,h),interpolation=cv2.INTER_LINEAR)
        heat=cv2.applyColorMap(np.uint8(np.clip(a/vmax,0,1)*255),cv2.COLORMAP_INFERNO)[:,:,::-1]
        out=(.5*out+.5*heat).astype(np.uint8)
    contours,_=cv2.findContours(gt.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out,contours,-1,(255,35,35),max(2,int(w/500)))
    if active is not None:
        gh,gw=active.shape
        for y,x in zip(*np.where(active)):
            cv2.rectangle(out,(int(x*w/gw),int(y*h/gh)),(int((x+1)*w/gw),int((y+1)*h/gh)),(0,255,255),max(2,int(w/500)))
    if peak is not None:
        y,x=peak;cv2.drawMarker(out,(x,y),(255,255,0),cv2.MARKER_CROSS,max(15,int(w/30)),max(2,int(w/500)))
    return out

def main(protocol,run):
    p=read(protocol);require(p['status']=='FROZEN' and sha(__file__)==p['evaluator_sha256'],'evaluator/protocol')
    seal=read(run/'prediction_seal.json');require(seal['protocol_sha256']==sha(protocol),'seal protocol')
    require(seal['status']=='SEALED_PRE_GT' and seal['GT_decodes']==0 and seal['threshold_sha256']==p['threshold_sha256'],'pre-GT seal')
    require(sha(run/'forward_ledger.jsonl')==seal['forward_ledger_sha256'],'forward ledger')
    for f,k in [('cohort.json','cohort_sha256'),('predictions/manifest.json','manifest_sha256'),('feature_manifest.json','feature_manifest_sha256'),('parity.json','parity_sha256')]:require(sha(run/f)==seal[k],f)
    require(sha(p['threshold_path'])==p['threshold_sha256'],'frozen thresholds')
    source=Path(p['source_run'])
    for f,h in p['parent_sha256'].items():require(sha(source/f)==h,'parent '+f)
    bp=read(source/'protocol.json');data=Path(bp['data_root']);co=read(run/'cohort.json')
    lookup={r['id']:r for r in co['samples']};records=read(run/'predictions/manifest.json')
    require(len(records)==546 and len({(r['id'],r['seed']) for r in records})==546,'complete unique predictions')
    require({(r['id'],r['seed']) for r in records}=={(id,seed) for id in lookup for seed in p['seeds']},'prediction IDs')
    for r in records:require(sha(run/'predictions'/r['file'])==r['sha256'],'all predictions before GT')
    for q in co['samples']:
        if q['label']:require(sha(data/q['mask'])==q['mask_sha256'],'all masks before GT')
    taus={(r['class_name'],r['seed'],r['arm']):r['threshold'] for r in read(p['threshold_path']) if r['arm'] in ['official','raw_two_layer']}
    out=run/'evaluation';require(not out.exists(),'new output');out.mkdir();(out/'cards').mkdir()
    rows=[];spatial=[];bound={};gtcache={};font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    for r in records:
        q=lookup[r['id']];cls=r['class_name'];seed=r['seed'];f=run/'predictions'/r['file'];require(sha(f)==r['sha256'],'prediction identity')
        with np.load(f) as z:d=z['deep'].copy();mean=z['independent_mean'].copy();keep=z['keep'].copy().reshape(d.shape);hw=tuple(map(int,z['native_hw']))
        mid=2*mean-d;require(mid.min()>=-1e-12,'middle domain');rescue=np.sqrt(d*np.maximum(mid,0));score=float(rescue.max());idx=int(rescue.argmax())
        official=float(np.sort(d.ravel())[-max(1,int(d.size*.01)):].mean());require(abs(score-r['rescue_score'])<1e-14 and abs(official-r['official_score'])<1e-14,'score parity')
        tau=taus[cls,seed,'raw_two_layer'];base=official>taus[cls,seed,'official'];trigger=score>tau;alarm=base or trigger
        active=rescue>tau;changed=bool(alarm!=base)
        if q['id'] not in gtcache:
            if q['label']:
                f=data/q['mask'];require(sha(f)==q['mask_sha256'],'GT hash');bound[str(f)]=q['mask_sha256'];gt=cv2.imread(str(f),cv2.IMREAD_GRAYSCALE)>0
                require(gt.shape==hw,'GT native geometry')
            else:gt=np.zeros(hw,bool)
            gtcache[q['id']]=gt
        gt=gtcache[q['id']];frac=cv2.resize(gt.astype(np.float64),(d.shape[1],d.shape[0]),interpolation=cv2.INTER_AREA)
        gy,gx=divmod(idx,d.shape[1]);py=min(hw[0]-1,int((gy+.5)*hw[0]/d.shape[0]));px=min(hw[1]-1,int((gx+.5)*hw[1]/d.shape[1]))
        touched=int(np.sum(active & (frac>0)));area=float(frac[active].sum());eligible_gt=frac>0
        gt_evidence_max=float(rescue[eligible_gt].max()) if eligible_gt.any() else 0.
        result=dict(id=q['id'],class_name=cls,seed=seed,label=q['label'],official_score=official,rescue_score=score,
            official_threshold=taus[cls,seed,'official'],rescue_threshold=tau,official_alarm=bool(base),rescue_trigger=bool(trigger),candidate_alarm=bool(alarm),
            changed=changed,active_cells=int(active.sum()),active_gt_cells=touched,active_gt_area_cells=area,
            max_GT_overlapping_cell_score=gt_evidence_max,witness_index=idx,witness_gt_fraction=float(frac.flat[idx]),
            witness_center_in_GT=bool(gt[py,px]),witness_native_y=py,witness_native_x=px,
            location_status='GT_GRID_SUPPORTED' if touched else 'NO_GT_OVERLAP_REQUIRES_VISUAL',
            joint_margin=max(official-taus[cls,seed,'official'],score-tau))
        rows.append(result)
        if changed:
            rgbfile=data/q['image'];require(sha(rgbfile)==q['sha256'],'RGB hash');bound[str(rgbfile)]=q['sha256']
            rgb=cv2.cvtColor(cv2.imread(str(rgbfile)),cv2.COLOR_BGR2RGB)
            show=[visual(rgb,None,gt,1),visual(rgb,d,gt,.5),visual(rgb,rescue,gt,1.5*tau),visual(rgb,None,gt,1,active,(py,px))]
            card=Image.new('RGB',(1280,650),'white');dr=ImageDraw.Draw(card)
            title=f'{cls} {"A" if q["label"] else "N"} {Path(q["id"]).stem} / seed{seed} | rescue {score:.5f} > {tau:.5f}; GT cells {touched}/{int(active.sum())}'
            dr.text((6,4),title,font=font,fill='black')
            for j,(im,label) in enumerate(zip(show,['RGB / red=GT','Official deep grid','Two-layer rescue grid','cyan=ALL firing cells; yellow=peak'])):
                dr.text((320*j+5,28),label,font=font,fill='black');card.paste(fit(im),(320*j+5,52))
            side=max(80,int(min(hw)*.22));y0,y1=max(0,py-side//2),min(hw[0],py+side//2);x0,x1=max(0,px-side//2),min(hw[1],px+side//2)
            dr.text((6,305),'Argmax crop for diagnosis only. Display-cell rectangles are not ViT receptive fields.',font=font,fill='black')
            for j,im in enumerate(show):card.paste(fit(im[y0:y1,x0:x1],(310,300)),(320*j+5,335))
            file=f'cards/{cls}_{"A" if q["label"] else "N"}_{Path(q["id"]).stem}_s{seed}.jpg';card.save(out/file,quality=91)
            spatial.append(dict(**result,file=file,grid_hw=list(d.shape),active_indices=np.flatnonzero(active).tolist(),
                active_GT_fractions=frac[active].tolist(),active_deep=d[active].tolist(),active_middle=mid[active].tolist(),
                native_GT_pixels=int(gt.sum()),background_class='PENDING_VISUAL_REVIEW' if not touched else 'NOT_ASSUMED',
                source_RGB_sha256=q['sha256'],source_mask_sha256=q['mask_sha256']))
    with (out/'per_image.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    save(out/'spatial.json',spatial)
    groups=[]
    for cls in p['classes']:
        for seed in p['seeds']:
            rs=[r for r in rows if r['class_name']==cls and r['seed']==seed]
            groups.append(dict(class_name=cls,seed=seed,normal=sum(not r['label'] for r in rs),anomaly=sum(r['label'] for r in rs),
                baseline_FP=sum(r['official_alarm'] and not r['label'] for r in rs),baseline_FN=sum(not r['official_alarm'] and r['label'] for r in rs),
                candidate_FP=sum(r['candidate_alarm'] and not r['label'] for r in rs),candidate_FN=sum(not r['candidate_alarm'] and r['label'] for r in rs),
                rescued_FN=sum(r['changed'] and r['label'] for r in rs),new_FP=sum(r['changed'] and not r['label'] for r in rs),
                rescued_GT_supported=sum(r['changed'] and r['label'] and r['active_gt_cells']>0 for r in rs),
                rescued_no_GT=sum(r['changed'] and r['label'] and r['active_gt_cells']==0 for r in rs)))
    totals={k:sum(g[k] for g in groups) for k in ['normal','anomaly','baseline_FP','baseline_FN','candidate_FP','candidate_FN','rescued_FN','new_FP','rescued_GT_supported','rescued_no_GT']}
    require(all(not r['official_alarm'] or r['candidate_alarm'] for r in rows),'OR protection')
    rng=np.random.default_rng(20261103);effects={id:np.array([sum(r['changed'] and r['label'] for r in rows if r['id']==id),sum(r['changed'] and not r['label'] for r in rows if r['id']==id)]) for id in lookup};boot=[]
    strata=[sorted(q['id'] for q in co['samples'] if q['class_name']==cls and q['label']==y) for cls in p['classes'] for y in (0,1)]
    for _ in range(2000):boot.append(np.sum([effects[id] for ids in strata for id in rng.choice(ids,len(ids),replace=True)],axis=0)/[totals['anomaly'],totals['normal']])
    summary=dict(status='COMPLETE_PENDING_VISUAL_CLASSIFICATION',scope=p['scope'],groups=groups,totals=totals,
        empirical_gate='PASS_BINARY_COUNTS_ONLY' if totals['rescued_FN']>0 and totals['new_FP']==0 else 'FAIL_NO_GO',
        unique_normal=46,unique_anomaly=136,unique_rescued_ids=sorted({r['id'] for r in rows if r['changed'] and r['label']}),
        unique_new_FP_ids=sorted({r['id'] for r in rows if r['changed'] and not r['label']}),
        paired_source_bootstrap95_recall_gain_FPR_increase=np.quantile(boot,[.025,.975],axis=0).tolist(),
        pixel_maps='original official deep maps remain unchanged; rescue evidence not substituted for segmentation',
        new_FN=0,threshold_refit=False,background_warning='GT miss is not background; all triggering cells must be visually checked. GT cell overlap is spatial support, not causal proof.',
        inference_limit='Historical exposure; no untouched confirmation claim. Zero observed new FP is not a population guarantee.')
    save(out/'summary.json',summary)
    for f,h in bound.items():require(sha(f)==h,'diagnostic input mutated')
    require(sha(run/'predictions/manifest.json')==seal['manifest_sha256'],'prediction mutation')
    save(out/'receipt.json',dict(status='COMPLETE',protocol_sha256=sha(protocol),evaluator_sha256=sha(__file__),prediction_seal_sha256=sha(run/'prediction_seal.json'),
        GT_decodes=sum(q['label'] for q in co['samples']),new_encoder_forwards=0,input_sha256=bound,
        output_sha256={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))
    print(json.dumps(totals),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();main(a.protocol,a.run)
