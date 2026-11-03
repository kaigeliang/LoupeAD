"""Render deterministic paired development cases; no model execution or selection tuning."""
import argparse,hashlib,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import ROOT,OUT,save_json,sha256
from audit_depth_screen import ap_binary

PLAN=ROOT/'research/outputs/miss_atlas_diagnostic_v1/plan.json'


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--previous-run',type=Path,required=True);args=p.parse_args()
    plan=json.loads(PLAN.read_text())
    if sha256(__file__)!=plan['script_sha256']:raise ValueError('SCRIPT_MISMATCH')
    for name,digest in plan['input_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('INPUT_MISMATCH:'+name)
    run=args.output.resolve()
    if run.exists() or ROOT/'runs' not in run.parents:raise ValueError('NEW_RUN_REQUIRED')
    selection=json.loads((OUT/'selection_manifest.json').read_text()); prepared=json.loads((OUT/'prepared_files.json').read_text())
    files={x['source_path']:x for x in prepared['files']};samples={x['image']:x for x in selection['samples']}
    scores=json.loads((ROOT/plan['crossscreen_decisions']).read_text());cross=json.loads((ROOT/plan['crossscreen_summary']).read_text())
    failures=sorted((x['class'],x['image']) for x in cross['persistent_baseline_misses'] if not x['rescued_by_any_seed_any_fixed_screen'])
    if len(failures)!=6 or sum(c=='cashew' for c,_ in failures)!=4 or sum(c=='macaroni1' for c,_ in failures)!=2:raise ValueError('FAILURE_GROUP_MISMATCH')
    grouped={}
    for row in scores:
        if row['label']=='anomaly':grouped.setdefault((row['class'],row['image']),[]).append(row['baseline'])
    controls=[]
    for cls,count in (('cashew',4),('macaroni1',2)):
        eligible=[image for (c,image),v in grouped.items() if c==cls and len(v)==3 and all(v)]
        eligible.sort(key=lambda x:hashlib.sha256(('miss-atlas-v1|'+x).encode()).hexdigest())
        if len(eligible)<count:raise ValueError('INSUFFICIENT_CONTROLS')
        controls.extend((cls,image) for image in eligible[:count])
    cases=[('unrescued',c,i) for c,i in failures]+[('detected_control',c,i) for c,i in controls]
    previous_metrics=json.loads((ROOT/plan['baseline_patch_metrics']).read_text())
    by_key={(x['class'],x['seed'],x['image']):x for x in previous_metrics if x['k']==4 and x['status']=='OK'}
    font=ImageFont.load_default(); panels=[];receipts=[];run.mkdir(parents=True)
    for index,(group,cls,image) in enumerate(cases):
        r=samples[image];mask=r['mask']
        if r['role']!='development_query' or r['label']!='anomaly' or not mask:raise ValueError('ROLE_MISMATCH')
        for path in (image,mask):
            target=args.data_root/path
            if files[path]['sha256']!=sha256(target):raise ValueError('SOURCE_HASH_MISMATCH')
        rgb=cv2.cvtColor(cv2.imread(str(args.data_root/image),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        rawmask=cv2.imread(str(args.data_root/mask),cv2.IMREAD_GRAYSCALE)
        if rgb.shape[:2]!=rawmask.shape or not np.any(rawmask):raise ValueError('MASK_GEOMETRY_ERROR')
        token=hashlib.sha256(image.encode()).hexdigest()[:16]
        geo=json.loads((args.previous_run/f'geometry_{token}.json').read_text()); gh,gw=geo['grid_hw'];rh,rw=geo['resized_hw']
        if list(rgb.shape[1::-1])!=geo['original_wh']:raise ValueError('IMAGE_GEOMETRY_ERROR')
        gt=np.load(args.previous_run/f'gt_{token}.npz')['occupancy'].ravel()>0
        maps=np.load(args.previous_run/cls/'seed17'/'k4'/f'{token}.npz');grid=maps['global_1nn'].reshape(gh,gw)
        if abs(ap_binary(gt,grid.ravel())-by_key[(cls,17,image)]['global_1nn_ap'])>1e-12:raise ValueError('BASELINE_MAP_AP_MISMATCH')
        resized=np.asarray(Image.fromarray(rgb).resize((rw,rh),resample=Image.Resampling.BICUBIC))[:gh*14,:gw*14]
        resized_gt=cv2.resize(rawmask,(rw,rh),interpolation=cv2.INTER_NEAREST)[:gh*14,:gw*14]>0
        if not np.any(resized_gt):raise ValueError('GT_DISAPPEARS_AT_RESIZE')
        heat=cv2.resize(grid.astype('float32'),(gw*14,gh*14),interpolation=cv2.INTER_LINEAR)
        high=float(heat.max());heat_normalized=(np.clip(heat/high,0,1)*255).astype(np.uint8) if high>0 else np.zeros_like(heat,dtype=np.uint8)
        colormap=cv2.cvtColor(cv2.applyColorMap(heat_normalized,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
        heat_overlay=np.uint8(0.55*resized+0.45*colormap);gt_overlay=resized.copy();gt_overlay[resized_gt]=np.uint8(.55*gt_overlay[resized_gt]+.45*np.array([0,255,0]))
        ys,xs=np.where(resized_gt);pad=28;x0=max(0,int(xs.min())-pad);x1=min(resized.shape[1],int(xs.max())+pad+1);y0=max(0,int(ys.min())-pad);y1=min(resized.shape[0],int(ys.max())+pad+1)
        crop=gt_overlay[y0:y1,x0:x1]
        canvas=Image.new('RGB',(1200,270),'white');draw=ImageDraw.Draw(canvas)
        draw.text((8,5),f'{group} | {cls} | {Path(image).name} | seed17 | baseline grid AP={by_key[(cls,17,image)]["global_1nn_ap"]:.3f}',fill='black',font=font)
        for j,(title,array) in enumerate((('original',resized),('GT overlay green',gt_overlay),('baseline heat: per-image scale',heat_overlay),('GT-guided crop',crop))):
            im=Image.fromarray(array);im.thumbnail((292,225),Image.Resampling.LANCZOS)
            x=j*300+(300-im.width)//2;y=30+(225-im.height)//2;canvas.paste(im,(x,y));draw.text((j*300+5,255),title,fill='black',font=font)
        panels.append(canvas)
        receipts.append({'group':group,'class':cls,'image':image,'mask':mask,'seed':17,'raw_image_sha256':files[image]['sha256'],'raw_mask_sha256':files[mask]['sha256'],
                         'baseline_grid_sha256':sha256(args.previous_run/cls/'seed17'/'k4'/f'{token}.npz'),
                         'gt_grid_sha256':sha256(args.previous_run/f'gt_{token}.npz'),'original_wh':geo['original_wh'],
                         'grid_hw':geo['grid_hw'],'visible_gt_pixels':int(resized_gt.sum()),'gt_grid_positive':int(gt.sum()),
                         'gt_crop_xyxy':[x0,y0,x1,y1],'baseline_grid_ap':by_key[(cls,17,image)]['global_1nn_ap']})
    for group in ('unrescued','detected_control'):
        selected=[panels[i] for i,x in enumerate(cases) if x[0]==group];atlas=Image.new('RGB',(1200,270*len(selected)),'white')
        for j,panel in enumerate(selected):atlas.paste(panel,(0,270*j))
        atlas.save(run/f'{group}.jpg',quality=92)
    save_json(run/'case_manifest.json',{'status':'ATLAS_BUILT','case_count':len(cases),'cases':receipts,
       'atlas_sha256':{group:sha256(run/f'{group}.jpg') for group in ('unrescued','detected_control')},
       'plan_sha256':sha256(PLAN),'new_model_forwards':0,'confirmation_opened':False,
       'scope':'Development GT-guided diagnostic, displayed heatmap scaled per image. Not a blinded human review, candidate test, pixel-level inference or independent confirmation.'})
    print(json.dumps({'status':'ATLAS_BUILT','case_count':len(cases),'groups':[x[0] for x in cases]},indent=2))

if __name__=='__main__':main()
