"""Stratified error selection, descriptive categories and reviewable source-linked galleries."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.course.common import DATA,RUN,read,save,key,protocol,sha
from research.course.models import rgb,align_template,top_score
from research.course.operating import operating_mask
OUT=ROOT/'research/outputs/course_p1p2'
IDS=['template_common448','ae_common448','ad_common448_k4_s17','ac_common448']
SHORT={'template_common448':'Template + ECC','ae_common448':'Conv. AE','ad_common448_k4_s17':'AD K4 seed17','ac_common448':'AnomalyCLIP'}


def array(row):
    path=RUN/'predictions'/row['configuration']/row['class_name']/f'{key(row["image"])}.npz'
    with np.load(path) as z:return z['map'].copy()


def select():
    previous=OUT/'failure_cases.json'
    if previous.exists() and any(r.get('review_status')=='VISUALLY_REVIEWED' for r in read(previous)['cases']):
        raise RuntimeError('Reviewed cases preserved; do not overwrite review notes when resuming reporting. Run only the remaining stages.')
    p,m=protocol();rows=read(OUT/'predictions.json');components=read(OUT/'original_components.json')
    errors=[r for r in rows if r['configuration'] in IDS and r['result'] in ['FP','FN']]
    for r in errors:r['normalized_operating_margin']=abs(r['score']-r['threshold'])/max(abs(r['threshold']),1e-12)
    errors.sort(key=lambda r:(-r['normalized_operating_margin'],r['image'],r['configuration']))
    chosen=[];used=set()
    def pick(candidates):
        for r in candidates:
            if r['image'] not in used:chosen.append(r.copy());used.add(r['image']);return True
        return False
    for kind in ['FP','FN']:pick(r for r in errors if r['result']==kind)
    for cls in m['classes']:pick(r for r in errors if r['class_name']==cls)
    while len(chosen)<20:
        changed=False
        for cid in sorted(IDS,key=lambda cid:sum(r['configuration']==cid for r in chosen)):
            if len(chosen)>=20:break
            changed=pick(r for r in errors if r['configuration']==cid) or changed
        if not changed:break
    assert len(chosen)>=20,'Fewer than 20 distinct error images; report actual coverage, do not fabricate errors'
    for i,r in enumerate(chosen):
        r['case_id']=f'C{i+1:02d}';a=array(r);matching=[c for c in components if c['configuration']==r['configuration'] and c['image']==r['image']]
        local_hit=any(c['detected_any'] for c in matching)
        if r['result']=='FN':
            small=bool(matching) and max(c['equivalent_area_448'] for c in matching)<=196
            category='FN_small_defect_weak_response' if small and not local_hit else 'FN_local_image_decision_disagreement' if local_hit else 'FN_weak_local_anomaly_response'
        elif a.max()<=r['map_threshold']:category='FP_global_local_decision_disagreement'
        elif r['extra'].get('ecc_failure'):category='FP_with_registration_fallback'
        else:
            positive=a>r['map_threshold'];edge=np.zeros_like(positive);edge[:32]=edge[-32:]=True;edge[:,:32]=edge[:,-32:]=True
            fraction=float((positive&edge).sum()/max(1,positive.sum()))
            category='FP_border_dominated_response' if fraction>.5 else 'FP_normal_appearance_response'
            r['positive_response_border_fraction']=fraction
        r.update(suggested_category=category,review_status='PENDING_VISUAL_REVIEW',review_note='',localization_components=matching,map_peak=float(a.max()),raw_map_relative_path=str((RUN/'predictions'/r['configuration']/r['class_name']/f'{key(r["image"])}.npz').relative_to(ROOT)))
    save(OUT/'failure_cases.json',dict(status='SELECTED_AWAITING_VISUAL_REVIEW',selection='20 distinct images; FP/FN and class coverage, balanced methods, largest relative operating margins; post-hoc explanatory examples, not parameter selection',cases=chosen))


def reconstruct():
    import torch
    from scipy.ndimage import gaussian_filter
    from research.course.models import ConvAE
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False
    cases=read(OUT/'failure_cases.json')['cases'];folder=OUT/'figures/failure_diagnostics';folder.mkdir(parents=True,exist_ok=True)
    for cls in sorted({r['class_name'] for r in cases if r['configuration']=='ae_common448'}):
        model=ConvAE().cuda();checkpoint=RUN/'ae'/cls/'best.pth';state=torch.load(checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(state['model']);model.eval().requires_grad_(False)
        for row in cases:
            if row['class_name']!=cls or row['configuration']!='ae_common448':continue
            x=torch.from_numpy(rgb(row['image']).transpose(2,0,1).copy()).float()[None].cuda()/255
            with torch.inference_mode():y=model(x);error=(y-x).square().mean(1)[0].cpu().numpy()
            score=top_score(gaussian_filter(error,4));assert abs(score-row['score'])<2e-5
            image=(y[0].permute(1,2,0).cpu().numpy()*255).clip(0,255).round().astype(np.uint8)
            dest=folder/f'{row["case_id"]}_reconstruction.png';Image.fromarray(image).save(dest)
            save(dest.with_suffix('.json'),dict(image=row['image'],checkpoint_sha256=sha(checkpoint),formal_score_abs_error=abs(score-row['score']),gradients=False,role='post-hoc illustration; no parameter updates'))
        del model;torch.cuda.empty_cache()


def render():
    data=read(OUT/'failure_cases.json');cases=data['cases'];folder=OUT/'figures/failures';folder.mkdir(parents=True,exist_ok=True)
    for page in range((len(cases)+3)//4):
        subset=cases[page*4:page*4+4];fig,axes=plt.subplots(len(subset),5,figsize=(15,3.7*len(subset)),squeeze=False)
        for axs,row in zip(axes,subset):
            source=rgb(row['image']);a=array(row);gt=np.zeros((448,448),bool) if not row['mask'] else np.asarray(Image.open(DATA/row['mask']).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
            axs[0].imshow(source);axs[0].set_title(f'{row["case_id"]}: {SHORT[row["configuration"]]} — {row["result"]}\n{row["class_name"]} / {Path(row["image"]).name}\nscore {row["score"]:.4f}, threshold {row["threshold"]:.4f}',fontsize=9)
            axs[1].imshow(source);axs[1].imshow(np.ma.masked_where(~gt,gt),cmap='Reds',alpha=.7,vmin=0,vmax=1);axs[1].set_title('Official GT (red)')
            axs[2].imshow(a/max(row['map_threshold'],1e-12),cmap='inferno',vmin=0,vmax=2);axs[2].set_title('Map / normal map threshold\nfixed display range [0, 2]')
            axs[3].imshow(operating_mask(a,row['map_threshold'],row['configuration']),cmap='gray',vmin=0,vmax=1);axs[3].set_title('Operating mask\n'+('3x3 closing' if row['configuration'].startswith('template') else 'Raw normal-only threshold'))
            if row['configuration'].startswith('template'):
                ref=rgb(row['extra']['reference']).astype(np.float32)/255
                if not row['extra']['ecc_failure']:ref=cv2.warpAffine(ref,np.asarray(row['extra']['warp'],np.float32),(448,448),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
                axs[4].imshow(ref);axs[4].set_title('Aligned normal template' if not row['extra']['ecc_failure'] else 'Normal template: ECC fallback')
            elif row['configuration'].startswith('ad_'):
                refs=row['extra']['reference_ids'];tiles=[cv2.resize(rgb(ref),(224,224)) for ref in refs];axs[4].imshow(np.concatenate([np.concatenate(tiles[:2],1),np.concatenate(tiles[2:],1)],0));axs[4].set_title('4 normal references\nunrotated views shown')
            elif row['configuration']=='ae_common448':
                path=OUT/'figures/failure_diagnostics'/f'{row["case_id"]}_reconstruction.png'
                assert path.exists(),'Generate AE reconstructions before final gallery'
                axs[4].imshow(Image.open(path));axs[4].set_title('AE reconstruction\nfixed best normal-val checkpoint')
            else:
                axs[4].bar(['Global score','Local max'],[row['score']/max(row['threshold'],1e-12),row['map_peak']/max(row['map_threshold'],1e-12)],color=['#235789','#a54800']);axs[4].axhline(1,color='k',ls='--');axs[4].set_title('Relative to separate\nnormal-only thresholds')
            for ax in axs[:4]:ax.axis('off')
            if row['configuration']!='ac_common448':axs[4].axis('off')
            for ax in axs:ax.title.set_fontsize(9)
        fig.suptitle('Post-hoc FP/FN audit — '+('VISUALLY REVIEWED' if all(r['review_status']=='VISUALLY_REVIEWED' for r in subset) else 'PENDING VISUAL REVIEW'),fontsize=12)
        fig.text(.5,.004,'Images/GT: VisA (Zou et al., SPot-the-Difference, ECCV2022), CC BY4.0. Maps/diagnostics: this experiment.',ha='center',fontsize=8)
        fig.subplots_adjust(left=.01,right=.99,bottom=.025,top=.94,wspace=.14,hspace=.35);fig.savefig(folder/f'failure_page_{page+1:02d}.png',dpi=180);plt.close(fig)
    # Same six deterministic anomaly images, all primary methods, no best-case search.
    p,m=protocol();rows=read(OUT/'predictions.json');lookup={(r['configuration'],r['image']):r for r in rows};by_image={s['image']:s for s in m['samples']}
    fig,axes=plt.subplots(6,6,figsize=(15,15))
    for axs,(cls,spec) in zip(axes,m['classes'].items()):
        image=next(image for image in spec['test'] if by_image[image]['label']);sample=by_image[image]
        axs[0].imshow(rgb(image));axs[0].set_title(cls);g=np.asarray(Image.open(DATA/sample['mask']).convert('L').resize((448,448),Image.Resampling.NEAREST))>0;axs[1].imshow(g,cmap='gray');axs[1].set_title('GT')
        for ax,cid in zip(axs[2:],IDS):
            row=lookup[cid,image];ax.imshow(array(row)/max(row['map_threshold'],1e-12),cmap='inferno',vmin=0,vmax=2);ax.set_title(f'{SHORT[cid]}\n{row["result"]}: {row["score"]:.3f}/{row["threshold"]:.3f}',fontsize=8)
        for ax in axs:ax.axis('off')
    fig.suptitle('First official anomaly ID per class — same images, common448, normal-threshold-scaled maps');fig.text(.5,.005,'Images/GT: VisA (Zou et al., SPot-the-Difference, ECCV2022), CC BY4.0. Maps: this experiment.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.015,1,1));fig.savefig(OUT/'figures/six_class_qualitative.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['select','reconstruct','render']);args=ap.parse_args();globals()[args.action]()
