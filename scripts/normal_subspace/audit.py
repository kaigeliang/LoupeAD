"""Independent portable score/image replay and bounded server raw reconstruction."""
import os,sys,argparse,csv,time
from pathlib import Path
sys.path.insert(0,os.environ.get('P3_SUBSPACE_REPO',str(Path(__file__).resolve().parents[2])))
from scripts.normal_subspace.core import ROOT,AF,OUT,ARMS,read,save,sha,gz,key,csvwrite,render
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score

def quantile(x,p):
    x=sorted(map(float,x));k=(len(x)-1)*p;i=int(k);return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(k-i)
def top_sort(x):
    x=np.asarray(x,dtype=np.float64).ravel();return float(np.sort(x)[-max(1,len(x)//100):].mean())
def main(scores,evaluation,out,cache=None):
    start=time.time();assert not out.exists();out.mkdir(parents=True);checkfiles=missing=0
    for base,seal in [(scores,'receipt.json'),(evaluation,'receipt.json')]:
        for n,h in read(base/seal)['artifacts'].items():
            if (base/n).exists():assert sha(base/n)==h;checkfiles+=1
            else:missing+=1
    assert not missing or cache is None,'SERVER_ARTIFACT_MISSING'
    rr=read(scores/'scores.json');params=read(scores/'parameters.json');metrics=read(evaluation/'metrics.json');scorechecks=fitchecks=imagechecks=rawchecks=0;errmax=metricerr=rawerr=0.
    for tag,p in params.items():
        cls,seed=tag.rsplit('_s',1);seed=int(seed);rows=[r for r in rr if r['class_name']==cls and r['seed']==seed];assert [r['index'] for r in rows]==list(range(len(rows)))
        for j,arm in enumerate(ARMS[:3]):
            for col,name in enumerate(['top','max']):
                x=[r['scalars'][j][col] for r in rows[:50]];assert abs(quantile(x,.5)-p[arm][name]['median'])<1e-12;assert abs(quantile(x,.75)-quantile(x,.25)-p[arm][name]['scale'])<1e-12;fitchecks+=2
            for r in rows:
                t,m=r['scalars'][j];s=max((t-p[arm]['top']['median'])/p[arm]['top']['scale'],(m-p[arm]['max']['median'])/p[arm]['max']['scale']);err=abs(s-r['scores'][arm]);assert err<1e-12;errmax=max(errmax,err);scorechecks+=1
            assert sorted(r['scores'][arm] for r in rows[50:100])[48]==p[arm]['threshold'];assert sorted(r['scalars'][j][1] for r in rows[50:100])[48]==p[arm]['pixel_threshold'];fitchecks+=2
        if cache:
            with np.load(scores/tag/'model.npz') as z:mu=z['mu'];comp=z['complement'];rand=z['random_complement'];eig=z['eigenvalues'];rank=int(z['rank'])
            assert eig[:rank].sum()/eig.sum()>=.99 and eig[:rank-1].sum()/eig.sum()<.99
            with np.load(cache/'banks'/cls/f'{seed}.npz') as z:b=z['bank'].astype(np.float64)
            assert np.max(np.abs(b.mean(0)-mu))<1e-12;rawchecks+=2
            grids=np.load(scores/tag/'grids.npy',mmap_mode='r');ad=np.load(scores/tag/'ad.npy',mmap_mode='r');scales=p['native_iqr_scales']
            for i in [0,49,50,99,100,len(rows)-1]:
                r=rows[i];fp=cache/'features'/f'{key(r["image"]+"|clean|448|0|None")}.npz'
                with np.load(fp) as z:q=z['features'];keep=z['keep'].astype(bool).ravel()
                q=(q/np.linalg.norm(q,axis=1,keepdims=True)).astype(np.float64)-mu
                d=[]
                for c in [comp,rand]:
                    reconstructed=q@c@c.T;v=np.sqrt(np.einsum('ij,ij->i',reconstructed,reconstructed));v[~keep]=0;d.append(v.reshape(32,32).astype(np.float32))
                expected=[d[0],.5*(ad[i]/scales[0]+d[0]/scales[1]),.5*(ad[i]/scales[0]+d[1]/scales[2])]
                for j,a in enumerate(expected):
                    e=float(np.max(np.abs(a-grids[i,j])));assert e<1e-6;rawerr=max(rawerr,e);rawchecks+=1
    with (evaluation/'predictions.csv').open() as f:pr=list(csv.DictReader(f))
    for m in metrics:
        rows=[r for r in pr if r['class_name']==m['class_name'] and int(r['seed'])==m['seed'] and r['arm']==m['arm']];y=np.array([int(r['label']) for r in rows],bool);v=np.array([float(r['score']) for r in rows]);pred=v>m['threshold'];calc=dict(auroc=roc_auc_score(y,v),ap=average_precision_score(y,v),recall=pred[y].mean(),fpr=pred[~y].mean(),TP=int(pred[y].sum()),FP=int(pred[~y].sum()),FN=int((~pred[y]).sum()),TN=int((~pred[~y]).sum()))
        for k,val in calc.items():e=abs(val-m[k]);assert e<1e-12;metricerr=max(metricerr,e);imagechecks+=1
        assert sum(int(r['hit_components']) for r in rows)==m['hit_components'];assert sum(int(r['hit_components']) for r in rows if r['decision']=='True')==m['joint_hit_components'];imagechecks+=2
    with (evaluation/'paired.csv').open() as f:paired=list(csv.DictReader(f))
    totals=[]
    for a in ARMS[:3]:
        for ctrl in ['AD_P','Amulti']:
            r=dict(arm=a,control=ctrl)
            for change in ['rescued_FN','lost_TP','corrected_FP','introduced_FP']:r[change]=sum(x['arm']==a and x['control']==ctrl and x['change']==change for x in paired)
            totals.append(r)
    csvwrite(out/'paired_totals.csv',totals)
    ev=read(evaluation/'receipt.json');gates=[];numeric=read(evaluation/'numeric.json');band=max(max(x['bin_delta'],x['exact_subset_delta']) for x in numeric if not x['full_exact'])*2
    for g in ev['gates']:
        a=g['arm'];m=ev['macro'][a];base=ev['macro']['AD_P'];small=[]
        for ctrl in ['AD_P','Amulti']:
            for k in ['pixel_ap','aupro_005']:
                if abs(m[k]-ev['macro'][ctrl][k])<=band:small.append(ctrl+':'+k)
        mechanism=all(m[k]>=ev['macro']['Random_NN'][k] for k in ['auroc','recall','pixel_ap']) and m['fpr']<=ev['macro']['Random_NN']['fpr']
        qualifies=g['qualifies_for_robustness'] and not small and mechanism
        gates.append(dict(**g,observed_pixel_marginal=small,vs_random_mechanism=mechanism,verified_qualifies_for_robustness=qualifies))
    save(out/'receipt.json',dict(status='PASS',file_hash_checks=checkfiles,large_artifacts_not_local=missing,score_checks=scorechecks,fit_checks=fitchecks,image_component_checks=imagechecks,raw_reconstruction_checks=rawchecks,score_max_error=errmax,image_max_error=metricerr,raw_max_error=rawerr,gates=gates,pixel_observed_band=band,source_sha256=sha(__file__),score_receipt_sha256=sha(scores/'receipt.json'),evaluation_receipt_sha256=sha(evaluation/'receipt.json'),elapsed_seconds=time.time()-start,limitation='No independent full pixel evaluator; exact subset and histogram sensitivity are numerical checks, not confidence intervals'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['scores','evaluation','out']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--cache',type=Path);main(**vars(p.parse_args()))
