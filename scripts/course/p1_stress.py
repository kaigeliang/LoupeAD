"""Evaluate fixed Part 1 models under paired, predeclared normal-only perturbations."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from scipy.ndimage import gaussian_filter
from research.course.common import RUN,PROTOCOL,read,save,sha,protocol,config_id,key
from research.course.models import rgb,top_score,align_template,ConvAE
from research.course.metrics import wilson,threshold as normal_threshold
OUT=ROOT/'research/outputs/course_p1p2'
STRESS=ROOT/'research/course/p1_stress_protocol.json'


def main():
    p,m=protocol();settings=read(STRESS)
    # Read only frozen calibration scores, so the diagnostic can run while the
    # independent full-pixel evaluator is still streaming its results.
    thresholds={}
    for cid in settings['methods']:
        thresholds[cid]={}
        for cls in m['classes']:
            cal=[s for s in m['samples'] if s['class_name']==cls and s['role']=='calibration']
            assert len(cal)==100
            scores=[read(RUN/'predictions'/cid/cls/f'{key(s["image"])}.json')['score'] for s in cal]
            thresholds[cid][cls]=normal_threshold(scores,p['target_fpr'])
    torch.set_num_threads(4);cv2.setNumThreads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False
    samples={s['image']:s for s in m['samples']};rows=[];checkpoint_hashes={}
    with torch.inference_mode():
        for cls,spec in m['classes'].items():
            ids=[image for image in spec['test'] if samples[image]['label']==0][:8];assert len(ids)==8
            references=[rgb(ref).astype(np.float32)/255 for ref in spec['references']['17']['4']];desc=np.stack([cv2.resize(r,(56,56)) for r in references])
            model=ConvAE().cuda();checkpoint=RUN/'ae'/cls/'best.pth';state=torch.load(checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(state['model']);model.eval().requires_grad_(False);checkpoint_hashes[cls]=sha(checkpoint)
            for image in ids:
                original=rgb(image)
                for condition,config in settings['conditions'].items():
                    changed=(original.astype(np.float32)*config['brightness']).clip(0,255).round().astype(np.uint8)
                    dx,dy=config['translation_xy']
                    if dx or dy:changed=cv2.warpAffine(changed,np.asarray([[1,0,dx],[0,1,dy]],np.float32),(448,448),borderMode=cv2.BORDER_REFLECT_101)
                    q=changed.astype(np.float32)/255;idx=int(np.argmin(((desc-cv2.resize(q,(56,56)))**2).mean((1,2,3))));ref=references[idx];aligned,_,_,failure=align_template(ref,q)
                    x=torch.from_numpy(q.transpose(2,0,1).copy())[None].cuda();err=(model(x)-x).square().mean(1)[0].cpu().numpy()
                    maps=[gaussian_filter(np.abs(q-aligned).mean(2),4),gaussian_filter(np.abs(q-ref).mean(2),4),gaussian_filter(err,4)]
                    for cid,amap in zip(settings['methods'],maps):
                        score=top_score(amap);threshold=thresholds[cid][cls]
                        if condition=='clean':
                            expected=read(RUN/'predictions'/cid/cls/f'{key(image)}.json')['score']
                            assert abs(score-expected)<2e-5
                        rows.append(dict(configuration=cid,class_name=cls,image=image,condition=condition,score=score,threshold=threshold,false_alarm=bool(score>threshold),ecc_failure=failure if cid=='template_common448' else None))
            del model;torch.cuda.empty_cache()
    summary=[]
    for cid in settings['methods']:
        clean={r['image']:r for r in rows if r['configuration']==cid and r['condition']=='clean'}
        for condition in settings['conditions']:
            values=[r for r in rows if r['configuration']==cid and r['condition']==condition];n=len(values);fp=sum(r['false_alarm'] for r in values)
            summary.append(dict(configuration=cid,condition=condition,normal_images=n,false_alarms=fp,fpr=fp/n,wilson95=wilson(fp,n),mean_score_change_vs_clean=float(np.mean([r['score']-clean[r['image']]['score'] for r in values])),clean_ok_to_stress_false_alarms=sum(r['false_alarm'] and not clean[r['image']]['false_alarm'] for r in values)))
    save(OUT/'p1_stress.json',dict(status='COMPLETE',protocol_sha256=sha(PROTOCOL),stress_protocol_sha256=sha(STRESS),checkpoint_hashes=checkpoint_hashes,summary=summary,samples=rows,limitation='48 paired normal tests under synthetic image transforms; no retuning or natural-shift generalization claim'))


if __name__=='__main__':main()
