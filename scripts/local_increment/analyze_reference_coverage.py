"""CPU audit of frozen feature coverage and calibration, not a new detector.

Query images only identify previously diagnosed regions. Reference/calibration
pools, weights, masks, scores and thresholds are never selected or modified.
Frozen rank-8 arithmetic is replayed with NumPy; no image encoder is loaded.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, hashlib, json, math, time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import erf
from scipy.spatial.distance import cdist

TARGETS={'capsules':'capsules/Data/Images/Normal/303.JPG','cashew':'cashew/Data/Images/Normal/272.JPG'}

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def save(f,x):
    with Path(f).open('x') as h:json.dump(x,h,indent=2,allow_nan=False,default=lambda v:v.item());h.write('\n')
def load(f):
    with np.load(f,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def adapt(x,state):
    x=np.asarray(x,np.float64);v=x@state['down.weight'].T
    v=v*.5*(1+erf(v/math.sqrt(2)));v=x+v@state['up.weight'].T
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
def nearest(q,bank,groups):
    ds=[];ix=[];per=[]
    names=sorted(set(groups));g=np.array(groups)
    for k in range(0,len(q),24):
        d=cdist(q[k:k+24].astype(np.float64),bank.astype(np.float64),'sqeuclidean')*.5
        j=d.argmin(1);ix.extend(j.tolist());ds.extend(d[np.arange(len(j)),j].tolist())
        per.extend(np.stack([d[:,g==n].min(1) for n in names],axis=1).tolist())
    return dict(distance=np.array(ds),index=np.array(ix),per_source=np.array(per),source_names=names)

def main(root,out,render):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=False);bound={}
    def bind(f,h=None):
        f=Path(f)
        if str(f) in bound:
            if h is not None:assert bound[str(f)]==h
            return
        v=sha(f);assert h is None or v==h,str(f);bound[str(f)]=v
    p=read(root/'protocol.json');run=root/'attempt01';seal=read(run/'prediction_seal.json')
    assert seal['status']=='SEALED_PRE_GT' and seal['updates']==0
    bind(root/'protocol.json',seal['protocol_sha256']);bind(run/'prediction_seal.json')
    for f,h in seal['files'].items():bind(run/f,h)
    records=read(run/'predictions.json');tau=read(run/'thresholds.json');arms=p['arms'];oi=arms.index('ordinary_top')
    parent=Path(p['parent']);bm=read(parent/'bank_manifest.json');fm={r['file']:r['sha256'] for r in read(parent/'feature_manifest.json')}
    co=read(parent/'cohort.json');bind(parent/'cohort.json',p['parent_sha256']['cohort.json'])
    bind(parent/'bank_manifest.json',p['parent_sha256']['bank_manifest.json']);bind(parent/'feature_manifest.json',p['parent_sha256']['feature_manifest.json'])
    checkpoints=read(run/'checkpoint_receipt.json')['checkpoints'];all_tokens=[];all_images=[];calrows=[];classinfo=[];maxerr=0.;cards=[]
    import torch  # File deserialization only, no nn.Module or forward execution.
    torch.set_num_threads(2)
    for cls,target in TARGETS.items():
        cr=next(r for r in checkpoints if r['class_name']==cls and r['arm']=='ordinary')
        bind(cr['file'],p['checkpoint_sha256'][cls+'/ordinary']);ck=torch.load(cr['file'],map_location='cpu',weights_only=True)
        assert ck['updates']==600;state={k:v.numpy().astype(np.float64) for k,v in ck['adapter'].items()}
        bmeta=next(b for b in bm if b['class_name']==cls and b['seed']==0);bind(parent/bmeta['file'],bmeta['sha256']);bank=load(parent/bmeta['file'])['deep']
        refs=[];sourcegroups=[];assembled=[]
        for block in bmeta['blocks']:
            bind(parent/block['feature_file'],fm[block['feature_file']]);z=load(parent/block['feature_file']);assembled.append(z['deep'])
            hw=list(map(int,z['grid_hw']));refs.extend(dict(id=block['image'],angle=block['angle'],token=i,grid_hw=hw) for i in range(len(z['deep'])));sourcegroups.extend([block['image']]*len(z['deep']))
        assert np.array_equal(bank,np.concatenate(assembled));del assembled
        calrec=[r for r in records if r['class_name']==cls and r['role']=='cal'];assert len(calrec)==20
        assert target not in {r['id'] for r in calrec}|set(sourcegroups)
        calfeatures=[];calmeta=[];calscores={};cal_maps=[]
        for r in calrec:
            bind(run/r['feature_file'],r['feature_sha256']);bind(run/r['file'],r['sha256']);f=load(run/r['feature_file']);m=load(run/r['file']);idx=np.flatnonzero(m['keep'])
            calfeatures.append(f['deep'][idx]);calmeta.extend(dict(id=r['id'],angle=0,token=int(i),grid_hw=list(map(int,f['grid_hw'])),official_distance=float(m['maps'][0,i]),ordinary_distance=float(m['maps'][oi,i])) for i in idx)
            calscores[r['id']]=(r['scores'][0],r['scores'][oi]);cal_maps.append(m['maps'])
        calbank=np.concatenate(calfeatures);calgroups=[r['id'] for r in calmeta]
        abank=adapt(bank,state);acal=adapt(calbank,state)
        # Calibration ranks and contractions include every normal query, never fit.
        cal0=np.array([r['scores'][0] for r in calrec]);cala=np.array([r['scores'][oi] for r in calrec]);tr=tau[cls]['ordinary_top']/tau[cls]['official']
        for r in calrec:calrows.append(dict(id=r['id'],class_name=cls,official=r['scores'][0],ordinary=r['scores'][oi],contraction=r['scores'][oi]/r['scores'][0]))
        srclabel={r['id']:r['label'] for r in co['samples']}
        for r in records:
            if r['class_name']!=cls or r['role']!='query' or srclabel[r['id']]!=0:continue
            b,a=r['scores'][0],r['scores'][oi]
            all_images.append(dict(id=r['id'],condition=r['condition'],class_name=cls,target=r['id']==target,
                official=b,ordinary=a,official_ratio=b/tau[cls]['official'],ordinary_ratio=a/tau[cls]['ordinary_top'],
                official_cal_below=int((cal0<b).sum()),ordinary_cal_below=int((cala<a).sum()),
                score_contraction=a/b,threshold_contraction=tr,
                log_margin_change=math.log(a/tau[cls]['ordinary_top'])-math.log(b/tau[cls]['official']),
                log_score_contraction=math.log(a/b),log_threshold_contraction=math.log(tr)))
        selected=[];queries=[];querymeta=[]
        for r in records:
            if r['id']!=target:continue
            bind(run/r['file'],r['sha256']);bind(run/r['feature_file'],r['feature_sha256']);m=load(run/r['file']);f=load(run/r['feature_file']);k=max(1,len(f['deep'])//100)
            t0=np.argsort(-m['maps'][0],kind='stable')[:k];ta=np.argsort(-m['maps'][oi],kind='stable')[:k];idx=np.union1d(t0,ta)
            for i in idx:
                assert m['keep'][i];queries.append(f['deep'][i]);querymeta.append(dict(id=target,class_name=cls,condition=r['condition'],token=int(i),grid_hw=list(map(int,f['grid_hw'])),
                    in_official_top=bool(i in t0),in_ordinary_top=bool(i in ta),ordinary_rank=int(np.where(ta==i)[0][0]+1) if i in ta else None,
                    official_distance=float(m['maps'][0,i]),ordinary_distance=float(m['maps'][oi,i])))
            selected.append(dict(condition=r['condition'],top_k=k,common=int(len(np.intersect1d(t0,ta))),union=int(len(idx))))
        q=np.array(queries);aq=adapt(q,state)
        matches={('official','ref'):nearest(q,bank,sourcegroups),('ordinary','ref'):nearest(aq,abank,sourcegroups),
                 ('official','cal'):nearest(q,calbank,calgroups),('ordinary','cal'):nearest(aq,acal,calgroups)}
        for n,d in enumerate(querymeta):
            for arm in ('official','ordinary'):
                rr=matches[arm,'ref'];cc=matches[arm,'cal'];err=abs(rr['distance'][n]-d[arm+'_distance']);maxerr=max(maxerr,err);assert err<2e-5
                ref=refs[int(rr['index'][n])];cal=calmeta[int(cc['index'][n])]
                d[arm+'_match']=dict(reference={**ref,'distance':float(rr['distance'][n])},calibration={**cal,'distance':float(cc['distance'][n])},
                    calibration_to_reference_distance_ratio=float(cc['distance'][n]/rr['distance'][n]),
                    cal_sources_closer_than_best_reference=int((cc['per_source'][n]<rr['distance'][n]).sum()),
                    reference_distances=dict(zip(rr['source_names'],map(float,rr['per_source'][n]))),
                    calibration_distances=dict(zip(cc['source_names'],map(float,cc['per_source'][n]))))
            all_tokens.append(d)
            if d['condition']=='clean' and d['ordinary_rank'] is not None and d['ordinary_rank']<=3:cards.append(d)
        classinfo.append(dict(class_name=cls,reference_sources=sorted(set(sourcegroups)),reference_tokens=len(bank),reference_rotations=8,
            cal_sources=len(calrec),cal_kept_tokens=len(calbank),selection=selected,
            caveat='cal20 clean kept tokens versusK4x8rot fullbank are unequal pools; nearest diagnostic, not augmented-bank result or semantic equivalence'))
        print('DONE '+cls,flush=True)
    save(out/'token_matches.json',all_tokens);save(out/'normal_image_calibration.json',all_images);save(out/'calibration_images.json',calrows)
    summaries=[]
    for cls in TARGETS:
        for cond in ['clean','nonclean']:
            rs=[r for r in all_tokens if r['class_name']==cls and r['in_ordinary_top'] and ((r['condition']=='clean')==(cond=='clean'))]
            for arm in ['official','ordinary']:
                ms=[r[arm+'_match'] for r in rs];ratios=[m['calibration_to_reference_distance_ratio'] for m in ms]
                summaries.append(dict(class_name=cls,condition=cond,space=arm,tokens=len(rs),
                    closer_cal_tokens=sum(x<1 for x in ratios),cal_ref_ratio_min_median_max=np.quantile(ratios,[0,.5,1]).tolist(),
                    median_closer_cal_sources=float(np.median([m['cal_sources_closer_than_best_reference'] for m in ms])),
                    nearest_ref_sources=dict(Counter(m['reference']['id'] for m in ms)),nearest_cal_sources=dict(Counter(m['calibration']['id'] for m in ms))))
    save(out/'summary.json',dict(status='CPU_CACHE_COVERAGE_AUDIT',classes=classinfo,coverage=summaries,
        max_fullbank_replay_error=maxerr,selected_tokens=len(all_tokens),normal_query_rows=len(all_images),
        interpretation='Distinguish numerical patch similarity, visual similarity, memory coverage and image-cal tail. No threshold/weight/bank changes; no new detector evaluation.'))
    if render:
        import cv2
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from PIL import Image
        from matplotlib.patches import Rectangle
        vr=out/'visuals';vr.mkdir();imagecache={}
        def rgb(meta):
            key=(meta['id'],meta['angle'])
            if key not in imagecache:
                f=Path(p['data_root'])/meta['id'];bind(f,co['identities'][meta['id']]['sha256'])
                with Image.open(f) as im:a=np.asarray(im.convert('RGB'))
                if meta['angle']:
                    h,w=a.shape[:2];a=cv2.warpAffine(a,cv2.getRotationMatrix2D((w/2,h/2),meta['angle'],1),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT)
                im=Image.fromarray(a);s=448/min(im.size);im=im.resize((int(im.width*s),int(im.height*s)),Image.Resampling.BICUBIC)
                gh,gw=meta['grid_hw'];imagecache[key]=np.asarray(im)[:gh*14,:gw*14]
            return imagecache[key]
        for cls in TARGETS:
            selected=sorted([r for r in cards if r['class_name']==cls],key=lambda r:r['ordinary_rank']);fig,axes=plt.subplots(3,5,figsize=(15,9))
            for j,r in enumerate(selected):
                metas=[dict(id=r['id'],angle=0,token=r['token'],grid_hw=r['grid_hw'])]+[r[a+'_match'][pool] for a,pool in [('official','reference'),('ordinary','reference'),('official','calibration'),('ordinary','calibration')]]
                titles=['query top '+str(r['ordinary_rank']),'official ref NN','ordinary ref NN','official cal NN','ordinary cal NN']
                for k,(m,title) in enumerate(zip(metas,titles)):
                    im=rgb(m);gh,gw=m['grid_hw'];yy,xx=divmod(m['token'],gw);y0=max(0,(yy-3)*14);x0=max(0,(xx-3)*14);y1=min(gh*14,(yy+4)*14);x1=min(gw*14,(xx+4)*14)
                    ax=axes[j,k];ax.imshow(im[y0:y1,x0:x1]);ax.add_patch(Rectangle((xx*14-x0,yy*14-y0),14,14,fill=False,edgecolor='red',linewidth=1.2));ax.axis('off')
                    ax.set_title(title+'\n'+Path(m['id']).name+' angle='+str(m['angle'])+' token='+str(m['token'])+('\nd='+str(round(m['distance'],5)) if 'distance' in m else ''),fontsize=8)
            fig.suptitle(cls+' fixed clean top3: RED=14px token; surrounding context. Similarity is not semantic equivalence.',fontsize=10);fig.tight_layout();fig.savefig(vr/(cls+'.jpg'),dpi=120);plt.close(fig)
        save(vr/'manifest.json',cards)
    for f,h in bound.items():assert sha(f)==h
    save(out/'receipt.json',dict(status='PASS_A_CPU_SELF_CHECK',encoder_forwards=0,training_updates=0,GPU_calls=0,new_GT_decodes=0,
        adapter_arithmetic='NumPy FP64 replay on existing features using exactly two frozen ordinary checkpoint matrices; no model module called',
        input_hashes=bound,script_sha256=sha(__file__),seconds=time.monotonic()-start,
        outputs={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--render',action='store_true');v=a.parse_args();main(v.root,v.output,v.render)
