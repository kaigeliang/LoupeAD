"""Post-hoc worst fallback examples, for explanation only; no candidate scores."""
import os,sys,argparse,csv,time
from pathlib import Path
sys.path.insert(0,os.environ.get('P3_DIAG_REPO',str(Path(__file__).resolve().parents[2])))
import numpy as np
from PIL import Image,ImageDraw
from scripts.p3_diagnosis.common import *
from scripts.moving_crop.geometry_v2 import fuse
from research.outputs.p3_crop_boundary_v1.evidence.crop6_v1.geometry import stress_rgb
def main(run,anchor,evaluation,assets,components,out):
    start=time.time();assert not out.exists();out.mkdir(parents=True)
    with components.open() as f:rows=list(csv.DictReader(f))
    scores={}
    for r in rows:
        if r['group']!='rejected_whole_only':continue
        scores.setdefault((r['image'],r['condition']),[]).append(float(r['delta_local_pro5']))
    choices=[];seen=set()
    for (im,c),d in sorted(scores.items(),key=lambda x:(np.mean(x[1]),x[0])):
        if im in seen:continue
        choices.append((im,c,float(np.mean(d))));seen.add(im)
        if len(choices)==3:break
    idx=read(run/'index.json');loc={(r['image'],r['condition']):i for i,r in enumerate(idx)};geo=read(run/'geometry.json');gidx=read(evaluation/'index.json');gloc={(r['image'],r['condition']):i for i,r in enumerate(gidx)};masks=np.load(evaluation/'masks.npz')['masks']
    whole=np.load(anchor/'groups/chewinggum_s17/rawmaps.npy',mmap_mode='r');crop=np.load(run/'crop_s17.npy',mmap_mode='r');support=np.load(run/'support.npy',mmap_mode='r');params=read(run/'parameters_s17.json')
    canvas=Image.new('RGB',(6*224,len(choices)*265),'white');draw=ImageDraw.Draw(canvas);meta=[]
    for row,(im,c,delta) in enumerate(choices):
        i=loc[im,c];g=masks[gloc[im,c]].astype(bool);rgb=np.asarray(Image.open(assets/'rgb'/im).convert('RGB'));rgb=stress_rgb(rgb,c)
        assert geo[i]['geometry'][1]['reasons']==['out_of_bounds'] and not support[i,1].any()
        panels=[Image.fromarray(rgb).resize((224,224)),Image.fromarray((g*255).astype(np.uint8)).convert('RGB').resize((224,224)),Image.fromarray((support[i,0]*255).astype(np.uint8)).convert('RGB').resize((224,224))]
        for a,j in [('StaticHi',0),('MovingHi',2),('MovingLo',3)]:
            p=params[a];v=fuse(whole[i,0],crop[i,j],support[i,j//2],p['whole_iqr'],p['crop_iqr']);z=np.clip(v/p['pixel_threshold']/2,0,1);color=np.stack([z,np.zeros_like(z),1-z],-1);panels.append(Image.fromarray((color*255).astype(np.uint8)).resize((224,224)))
        for col,panel in enumerate(panels):canvas.paste(panel,(col*224,row*265+30))
        draw.text((3,row*265),f"{Path(im).name} {c} | moving OOB -> whole-only | s17 maps, 3-seed component delta {delta:.4f}",fill='black')
        for col,title in enumerate(['RGB','GT','Static safe support','StaticHi / pixel tau','MovingHi / pixel tau','MovingLo / pixel tau']):draw.text((col*224+3,row*265+254),title,fill='black')
        meta.append(dict(image=im,condition=c,seed=17,three_seed_component_mean_delta_local_pro5=delta,reason='out_of_bounds',rgb_sha256=sha(assets/'rgb'/im),static_support_gt_coverage=float(support[i,0][g].mean()),moving_support_gt_coverage=0))
    canvas.save(out/'fallback_cases.png');save(out/'cases.json',dict(cases=meta,selection='Post-hoc3 worst mean component-local-PRO5 image/conditions among fallback, unique original images; seed17 display fixed',color='fixed map/pixel_threshold range0..2, same as original diagnostic gallery',source_sha256=sha(__file__),source_components_sha256=sha(components)))
    receipt(out,status='COMPLETE',model_forward_calls=0,gpu_used=False,elapsed_seconds=time.time()-start,scope='Illustration, no new scoring rule or inference')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['run','anchor','evaluation','assets','components','out']:p.add_argument('--'+n,type=Path,required=True)
    main(**vars(p.parse_args()))
