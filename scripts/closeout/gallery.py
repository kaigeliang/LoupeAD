"""Fixed post-hoc FP/FN gallery; does not select thresholds or methods."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.course.visa12_baselines.common import DATA,RUN,OUT,protocol,read,save,key,sha
from scripts.visa12.evaluate import load_map,gt
from research.course.operating import operating_mask
IDS=['template_common448','ae_common448','ad_common448_k4_s17','ac_common448']
def main():
    dest=OUT/'closeout/gallery';assert not dest.exists();dest.mkdir(parents=True)
    p,m=protocol();metrics=read(OUT/'metrics_by_class.json');errors=[]
    for s in m['samples']:
        if s['role']!='test':continue
        for cid in IDS:
            meta=read(RUN/'predictions'/cid/s['class_name']/f'{key(s["image"])}.json');v=metrics[cid][s['class_name']]
            pred=meta['score']>v['threshold'];kind='FN' if s['label'] and not pred else 'FP' if not s['label'] and pred else None
            if kind:errors.append(dict(**s,configuration=cid,score=meta['score'],threshold=v['threshold'],map_threshold=v['map_threshold'],result=kind))
    errors.sort(key=lambda r:(hashlib.sha256(r['image'].encode()).hexdigest(),r['configuration']))
    selected=[];used=set()
    def pick(rows):
        for r in rows:
            if r['image'] not in used:selected.append(r);used.add(r['image']);return True
        return False
    for c in m['classes']:
        for kind in ['FP','FN']:pick(r for r in errors if r['class_name']==c and r['result']==kind)
    while len(selected)<20:
        for cid in IDS:
            for kind in ['FP','FN']:
                if len(selected)<20:pick(r for r in errors if r['configuration']==cid and r['result']==kind)
    for i,r in enumerate(selected):r.update(case_id=f'N{i+1:02}',review_status='PENDING_VISUAL_REVIEW')
    pages=[]
    for start in range(0,20,5):
        fig,ax=plt.subplots(5,4,figsize=(12,14))
        for j,r in enumerate(selected[start:start+5]):
            a,meta=load_map(r['configuration'],r,True);source=np.asarray(Image.open(DATA/r['image']).convert('RGB').resize((448,448)));truth=gt(r);pred=operating_mask(a,r['map_threshold'],r['configuration'])
            ax[j,0].imshow(source);ax[j,0].set_title(f'{r["case_id"]} {r["class_name"]}/{Path(r["image"]).name}\n{r["configuration"]} {r["result"]}',fontsize=9)
            ax[j,1].imshow(truth,cmap='gray',vmin=0,vmax=1);ax[j,1].set_title('GT')
            ax[j,2].imshow(a,cmap='inferno');ax[j,2].set_title(f'score {r["score"]:.4g} / tau {r["threshold"]:.4g}',fontsize=9)
            ax[j,3].imshow(pred,cmap='gray');ax[j,3].set_title('Normal-calibrated pixel mask')
            for axy in ax[j]:axy.axis('off')
        fig.tight_layout();path=dest/f'cases{start//5+1}.png';fig.savefig(path,dpi=110);plt.close(fig);pages.append(dict(path=path.name,sha256=sha(path)))
    save(dest/'receipt.json',dict(status='RENDERED_PENDING_VISUAL_REVIEW',selection='hash-first distinct images; per-class FP/FN then method/error round robin; explanatory only',cases=selected,pages=pages,source_sha256=sha(__file__),source='VisA; model outputs frozen before selection'))
if __name__=='__main__':main()
