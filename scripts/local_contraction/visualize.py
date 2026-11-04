"""Post-evaluation fixed case cards; visualization does not alter predictions."""
import argparse
from pathlib import Path
import numpy as np
from run import read,save,sha,load,NEW

def render(root,supplement=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2
    from PIL import Image
    p=read(root/'protocol.json');out=root/'attempt01';ev=out/'evaluation';receipt=read(ev/'receipt.json')
    for f,h in receipt['outputs'].items():assert sha(ev/f)==h
    changes=read(ev/'changes.json');oldroot=Path(p['frozen_root']);old=oldroot/'attempt01';op=read(oldroot/'protocol.json');seal=read(old/'prediction_seal.json')
    records={(r['id'],r['condition']):r for r in read(out/'predictions.json')};olds={(r['id'],r['condition']):r for r in read(old/'predictions.json')};tau=read(out/'thresholds.json');oldt=read(old/'thresholds.json')
    acquisition=Path(op['acquisition']);ar=read(acquisition/'evaluation/receipt.json');assert sha(acquisition/'evaluation/receipt.json')==op['acquisition_sha256']['evaluation/receipt.json']
    olda={(r['id'],r['condition']):r for r in read(acquisition/'predictions.json')}
    candidates=[r for r in changes if r['arm']=='local_contraction' and r['control']=='ordinary_top'];selected=[]
    # Fixed post-evaluation descriptive coverage; no threshold/model selection.
    for kind in ['new_FP','removed_FP','new_FN','rescued_FN']:
        rs=sorted([r for r in candidates if r['transition']==kind],key=lambda r:(r['id'],r['condition']))
        selected.extend(rs[:6])
    selected.extend(r for r in candidates if r['transition']=='rescued_FN' and not r['support_GT'])
    if supplement:
        rows=read(ev/'rows.json');keys0={(r['id'],r['condition'],r['arm']):r for r in rows}
        ids={('cashew/Data/Images/Normal/272.JPG','clean')}
        ids.update((r['id'],r['condition']) for r in changes if r['arm']=='local_contraction' and r['transition']=='rescued_FN' and not r['support_GT'])
        selected=[]
        for id,cond in sorted(ids):
            r=dict(keys0[id,cond,'local_contraction']);r['transition']='retained_nonGT_alarm' if r['label'] else 'target_normal';selected.append(r)
    keys={(r['id'],r['condition']):r for r in selected};selected=list(keys.values());vr=ev/('visuals_supplement' if supplement else 'visuals');vr.mkdir();manifest=[];inputhash={}
    transforms={'clean':(1,0,0),'dim':(1.18,0,0),'bright':(.85,0,0),'rotate_plus':(1,0,12),'rotate_minus':(1,0,-12),'blur':(1,1,0),'combined':(1.18,1,12)}
    for start in range(0,len(selected),3):
        chunk=selected[start:start+3];fig,axes=plt.subplots(len(chunk),4,figsize=(15,3.8*len(chunk)),squeeze=False)
        for n,r in enumerate(chunk):
            key=(r['id'],r['condition']);rec=records[key];oldr=olds[key];z=load(out/rec['file']);m=z['maps'][0];hw=z['grid_hw'];h,w=map(int,hw*14);oldmap=load(old/oldr['file'])['maps'][op['arms'].index('ordinary_top')]
            gtfile='masks/'+Path(olda[key]['file']).name;assert sha(acquisition/'evaluation'/gtfile)==ar['outputs'][gtfile];gt=load(acquisition/'evaluation'/gtfile)['gt_fraction']
            img=Path(op['data_root'])/r['id'];assert sha(img)==seal['bindings'][str(img)];inputhash[str(img)]=sha(img)
            with Image.open(img) as im:
                im=im.convert('RGB');s=448/min(im.size);im=im.resize((int(im.width*s),int(im.height*s)),Image.Resampling.BICUBIC);rgb=np.asarray(im,dtype=np.float32)[:h,:w]/255
            gamma,blur,angle=transforms[r['condition']];rgb=np.power(rgb,gamma).astype(np.float32)
            if blur:rgb=cv2.GaussianBlur(rgb,(0,0),blur,borderType=cv2.BORDER_REFLECT_101)
            if angle:rgb=cv2.warpAffine(rgb,cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            axes[n,0].imshow(rgb);axes[n,0].set_title(Path(r['id']).name+' '+r['class_name']+' '+r['condition']+'\n'+r['transition']+' label='+str(r['label']),fontsize=8)
            for j,(title,v,t) in enumerate([('ordinary',oldmap,oldt[r['class_name']]['ordinary_top']),('local contraction',m,tau[r['class_name']]['local_contraction'])],1):
                axes[n,j].imshow(rgb,alpha=.45);axes[n,j].imshow(v.reshape(hw)/t,cmap='inferno',vmin=0,vmax=2,alpha=.7,extent=(0,w,h,0),interpolation='nearest');idx=np.argsort(-v,kind='stable')[:max(1,len(v)//100)];ys,xs=np.unravel_index(idx,hw);axes[n,j].scatter((xs+.5)*14,(ys+.5)*14,s=12,facecolors='none',edgecolors='lime');axes[n,j].set_title(title,fontsize=8)
            for ax in axes[n,:3]:
                if (gt>0).any():ax.contour((gt>0).reshape(hw),levels=[.5],colors=['cyan'],linewidths=.8,extent=(0,w,h,0))
                ax.axis('off')
            axes[n,3].plot(np.sort(oldmap)[-max(1,len(m)//100):][::-1]/oldt[r['class_name']]['ordinary_top'],label='ordinary');axes[n,3].plot(np.sort(m)[-max(1,len(m)//100):][::-1]/tau[r['class_name']]['local_contraction'],label='corrected');axes[n,3].axhline(1,color='gray');axes[n,3].legend(fontsize=8);axes[n,3].set_title('Normalized sorted top1%\nGT support='+str(r['support_GT']),fontsize=8)
            manifest.append(dict(id=r['id'],condition=r['condition'],transition=r['transition'],page=start//3,row=n,support_GT=r['support_GT']))
        fig.suptitle('Post-evaluation fixed sample; GREEN=top1% cells; CYAN=cached GT grid; RGB illustrative',fontsize=10);fig.tight_layout();fig.savefig(vr/('page_%03d.jpg'%(start//3)),dpi=105);plt.close(fig)
    save(vr/'manifest.json',manifest);save(vr/'receipt.json',dict(script_sha256=sha(__file__),policy=('target272 clean and all unique primary nonGT/unassessable rescues versus any control' if supplement else 'first6 sorted cases per primary-vs-ordinary transition plus all nonGT/unassessable rescues; deduplicated'),candidates=len(candidates),review_cards=len(selected),RGB_hashes=inputhash,outputs={f.name:sha(f) for f in vr.glob('*') if f.is_file()}))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--supplement',action='store_true');a=parser.parse_args();render(a.root,a.supplement)
