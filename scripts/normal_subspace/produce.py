"""Clean six-class screen. No GT is opened until scores are sealed."""
import sys,time,argparse,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.normal_subspace.core import *
def main(cache,out):
    began=time.time();plan=check();assert not out.exists();out.mkdir(parents=True)
    m=read(CROP/'assets/manifest.json');old={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in gz(AF/'scores.json.gz')};fits=read(AF/'normal_fits.json');thresholds=read(AF/'thresholds.json');pins=gz(AF/'new_feature_inventory.json.gz');banks={(r['class_name'],r['seed']):r for r in read(AF/'banks_metadata.json')};inputs={};rows=[];params={};qualification=[];parity=[]
    def auth(p,expected):
        h=sha(p);assert h==expected,p;inputs[str(p)]=h
    for cls,spec in m['classes'].items():
        ids=spec['normal_fit']+spec['normal_threshold']+spec['test'];q=[];keep=[]
        for image in ids:
            p=cache/'features'/f'{key(image+"|clean|448|0|None")}.npz';meta=read(p.with_suffix('.json'));assert meta['image']==image and meta['condition']=='clean' and meta['size']==448 and meta['angle']==0 and meta['synthetic_spec'] is None
            assert pins['runs/course_p3_af_v1/features/'+p.name]==meta['sha256'];auth(p,meta['sha256'])
            with np.load(p) as z:f=z['features'];k=z['keep'].astype(bool).ravel()
            assert f.shape==(1024,384) and k.shape==(1024,) and k.any();q.append(f/np.linalg.norm(f,axis=1,keepdims=True));keep.append(k)
        for seed in [17,29,43]:
            tag=f'{cls}_s{seed}';folder=out/tag;folder.mkdir();bp=cache/'banks'/cls/f'{seed}.npz';auth(bp,banks[cls,seed]['sha256']);assert banks[cls,seed]['references']==spec['references'][str(seed)]
            with np.load(bp) as z:bank=z['bank']
            assert bank.shape==(32768,384);mu,comp,rank,eig=fit_pca(bank);rng=np.random.default_rng(seed_for('pca-random-complement-v1',cls,seed));rand=np.linalg.qr(rng.standard_normal((384,384-rank)))[0]
            # Algebraic oracle and orthogonality on fixed bank rows, before test scoring.
            x=bank[np.arange(0,len(bank),257)].astype(np.float64)-mu;z=x@comp;rec=z@comp.T;err=float(np.max(np.abs(np.linalg.norm(z,axis=1)-np.linalg.norm(rec,axis=1))));assert err<1e-10
            assert np.max(np.abs(comp.T@comp-np.eye(384-rank)))<1e-10
            np.savez(folder/'model.npz',mu=mu,complement=comp,random_complement=rand,eigenvalues=eig,rank=rank)
            qualification.append(dict(class_name=cls,seed=seed,rank=rank,retained_variance=float(eig[:rank].sum()/eig.sum()),orthogonal_residual_error=err,model_bytes=int(mu.nbytes+comp.nbytes),old_bank_bytes=int(bank.nbytes)))
            raw=np.empty((len(ids),3,32,32),np.float32);multi=np.empty((len(ids),48,48),np.float32)
            for i,image in enumerate(ids):
                oldrow=old[cls,seed,image,'clean'];rp=cache/'raw'/str(seed)/cls/f'{key(image+"|clean")}.npz';auth(rp,oldrow['raw_sha256'])
                with np.load(rp) as z:a=z['AD'];hi=z['A672']
                raw[i,0]=a;multi[i]=combine_grids(a,hi,fits[cls][str(seed)]['AD'],fits[cls][str(seed)]['A672'],48)
                for j,c in enumerate([comp,rand],1):
                    d=residual(q[i],mu,c);d[~keep[i]]=0;raw[i,j]=d.reshape(32,32)
                e=max(abs(top(a)-oldrow['scores']['AD']),abs(top(multi[i])-oldrow['scores']['Amulti']),abs(float(render(a).max())-oldrow['ad_map_max']));assert e<2e-5,(tag,image,e)
                parity.append(dict(class_name=cls,seed=seed,image=image,error=e))
            scales=[scale50([top(a) for a in raw[:50,j]])['scale'] for j in range(3)]
            grids=np.empty((len(ids),3,32,32),np.float32);grids[:,0]=raw[:,1];grids[:,1]=.5*(raw[:,0]/scales[0]+raw[:,1]/scales[1]);grids[:,2]=.5*(raw[:,0]/scales[0]+raw[:,2]/scales[2]);np.save(folder/'grids.npy',grids);np.save(folder/'ad.npy',raw[:,0]);np.save(folder/'multi.npy',multi)
            pp={};values=np.array([[[top(g),float(render(g).max())] for g in row] for row in grids]);scores=[]
            for j,arm in enumerate(ARMS[:3]):
                pp[arm]=dict(top=scale50(values[:50,j,0]),max=scale50(values[:50,j,1]));v=readout(values[:,j],pp[arm]);pp[arm].update(threshold=float(np.sort(v[50:100])[48]),pixel_threshold=float(np.sort(values[50:100,j,1])[48]));scores.append(v)
            for arm,mm in [('AD_P',raw[:,0]),('Amulti',multi)]:pp[arm]=dict(threshold=thresholds[cls][str(seed)][arm],pixel_threshold=float(np.sort([render(a).max() for a in mm[50:100]])[48]))
            pp['native_iqr_scales']=scales;params[tag]=pp
            for i,image in enumerate(ids):
                prev=old[cls,seed,image,'clean'];rr=dict(class_name=cls,seed=seed,image=image,group='normal_fit' if i<50 else 'normal_threshold' if i<100 else 'test',index=i,scores={a:float(scores[j][i]) for j,a in enumerate(ARMS[:3])},scalars=values[i].tolist());rr['scores'].update({a:prev['scores'][a] for a in ['AD_P','Amulti','AD','E_mean']});rows.append(rr)
            print('sealed group',tag,'rank',rank,'elapsed',round(time.time()-began),flush=True);assert time.time()-began<3600,'CPU_CAP'
    save(out/'scores.json',rows);save(out/'parameters.json',params);save(out/'input_hashes.json',inputs);csvwrite(out/'qualification.csv',qualification);csvwrite(out/'control_parity.csv',parity)
    save(out/'receipt.json',dict(status='SCORES_SEALED',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),plan_sha256=sha(OUT/'plan.json'),artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()},GT_open_calls=0,gpu_used=False,encoder_forwards=0,elapsed_seconds=time.time()-began,control_parity_max=max(x['error'] for x in parity),rows=len(rows)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['cache','out']:p.add_argument('--'+n,type=Path,required=True)
    main(**vars(p.parse_args()))
