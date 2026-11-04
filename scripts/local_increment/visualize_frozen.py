"""Post-evaluation contact sheets. Rendering is not a new model or GT metric."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from acquisition_state import transform,CONDITIONS


def main(root):
    p=json.loads((root/'protocol.json').read_text());run=root/'attempt01'
    assert json.loads((run/'prediction_seal.json').read_text())['status']=='SEALED_PRE_GT'
    assert json.loads((run/'evaluation/receipt.json').read_text())['status']=='COMPLETE'
    changes=json.loads((run/'evaluation/changes.json').read_text())
    records={(r['id'],r['condition']):r for r in json.loads((run/'predictions.json').read_text())}
    old=Path(p['acquisition']);oldrec={(r['id'],r['condition']):r for r in json.loads((old/'predictions.json').read_text())}
    byid={}
    for c in changes:
        if c['candidate']!='protected_max' or c['control'] not in ('official','ordinary_max','raw_two_layer'):continue
        r=c['row'];byid.setdefault((r['id'],r['condition']),[]).append(c)
    def group(cs):
        r=cs[0]['row']
        if r['label']==0:return 0 if r['alarm'] else 3
        if not r['alarm']:return 1
        return 2 if not r['support_GT'] else 4
    keys=sorted(byid,key=lambda k:(group(byid[k]),k));out=run/'visuals';out.mkdir()
    tau=json.loads((run/'thresholds.json').read_text());cols=['official','raw_two_layer','ordinary_max','protected_max']
    arms=p['arms'];manifest=[]
    for start in range(0,len(keys),3):
        subset=keys[start:start+3];fig,axes=plt.subplots(len(subset),5,figsize=(18,3.8*len(subset)),squeeze=False)
        for rowidx,key in enumerate(subset):
            r=records[key];sample=byid[key][0]['row'];hw=tuple(r['grid_hw']);h,w=hw[0]*14,hw[1]*14
            with Image.open(Path(p['data_root'])/key[0]) as im:
                im=im.convert('RGB');scale=448/min(im.size)
                im=im.resize((int(im.width*scale),int(im.height*scale)),Image.Resampling.BICUBIC)
                rgb=np.asarray(im,dtype=np.float32)[:h,:w]/255
            _,g,b,a=next(c for c in CONDITIONS if c[0]==key[1]);rgb=transform(rgb,g,b,a)
            with np.load(run/r['file']) as z:maps=z['maps'].reshape(len(arms),*hw)
            with np.load(old/'evaluation/masks'/Path(oldrec[key]['file']).name) as z:gt=z['gt_fraction'].reshape(hw);valid=z['valid_fraction'].reshape(hw)
            axes[rowidx,0].imshow(rgb)
            axes[rowidx,0].set_title(key[0].split('/Data/')[0]+'/'+Path(key[0]).name+' '+key[1]+' label='+str(sample['label']),fontsize=9)
            for j,arm in enumerate(cols,1):
                ax=axes[rowidx,j];ax.imshow(rgb,alpha=.5);idx=arms.index(arm);heat=maps[idx]/tau[r['class_name']][arm]
                ax.imshow(heat,cmap='inferno',alpha=.72,vmin=0,vmax=1.5,extent=(0,w,h,0),interpolation='nearest')
                if gt.any():ax.contour(gt>0,levels=[.5],colors=['lime'],linewidths=.8,extent=(0,w,h,0))
                if (valid<1).any():ax.contour(valid<1,levels=[.5],colors=['cyan'],linewidths=.5,extent=(0,w,h,0))
                peak=np.unravel_index(maps[idx].argmax(),hw);ax.plot((peak[1]+.5)*14,(peak[0]+.5)*14,'wo',ms=4)
                score=r['scores'][idx];alarm=score>tau[r['class_name']][arm]
                if arm=='raw_two_layer':alarm=alarm or r['scores'][0]>tau[r['class_name']]['official']
                ax.set_title(arm+' score/tau='+str(round(score/tau[r['class_name']][arm],3))+' alert='+str(alarm),fontsize=9)
            for ax in axes[rowidx]:ax.axis('off')
            manifest.append(dict(id=key[0],condition=key[1],label=sample['label'],page=start//3,row=rowidx,group=group(byid[key]),
                comparisons=[dict(control=c['control'],candidate_alarm=c['row']['alarm'],control_alarm=c['control_row']['alarm'],candidate_GT=c['row']['support_GT'],control_GT=c['control_row']['support_GT']) for c in byid[key]]))
        fig.suptitle('GREEN: projected GT cells; CYAN: incomplete rotation support; WHITE: peak. Input rendering illustrative.',fontsize=10)
        fig.tight_layout();fig.savefig(out/f'page_{start//3:03d}.jpg',dpi=100);plt.close(fig)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'index.html').write_text('<meta charset="utf-8"><h1>Frozen local increment changed cases</h1>'+''.join('<img width="1800" src="'+f.name+'"><br>' for f in sorted(out.glob('page_*.jpg'))))
    (out/'receipt.json').write_text(json.dumps(dict(status='RENDERED_NOT_VISUALLY_REVIEWED',cases=len(keys),pages=(len(keys)+2)//3,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file()}),indent=2)+'\n')
    print(json.dumps(dict(cases=len(keys),pages=(len(keys)+2)//3)))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);main(a.parse_args().root)
