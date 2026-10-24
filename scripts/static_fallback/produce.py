"""Read frozen raw maps, fit on normals, seal scores before opening evaluation GT."""
import sys,time,argparse,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.static_fallback.core import *
def main(run,anchor,out):
    started=time.time();check_plan();assert not out.exists()
    idx=authenticate(run,anchor);geometry=read(run/'geometry.json');choice=routes(geometry);support=np.load(run/'support.npy',mmap_mode='r')
    assert all(bool(support[i,j//2].any()) for i,j in enumerate(choice))
    out.mkdir(parents=True);save(out/'index.json',idx)
    save(out/'routes.json',[dict(index=i,image=r['image'],condition=r['condition'],group=r['group'],raw_crop_index=int(choice[i]),route='moving' if choice[i]==2 else 'static_fallback',reasons=geometry[i]['geometry'][1]['reasons']) for i,r in enumerate(idx)])
    parity=[];tests=[0,49,50,99]+[i for c in CONDITIONS for i in [next(i for i,r in enumerate(idx) if r['group']=='test' and r['condition']==c),max(i for i,r in enumerate(idx) if r['group']=='test' and r['condition']==c)]]
    for seed in SEEDS:
        folder=anchor/'groups'/f'chewinggum_s{seed}';whole=np.load(folder/'rawmaps.npy',mmap_mode='r');crop=np.load(run/f'crop_s{seed}.npy',mmap_mode='r')
        p=dict(whole_iqr=fit([top(whole[i,0]) for i in range(50)])['iqr'],crop_iqr=fit([top(crop[i,choice[i]]) for i in range(50)])['iqr'])
        values=np.array([[top(a),float(a.max())] for i in range(700) for a in [amap(whole,crop,support,i,choice,p)]])
        p.update(top=fit(values[:50,0]),max=fit(values[:50,1]));v=score(values[:,0],values[:,1],p)
        p.update(threshold=float(np.sort(v[50:100])[48]),pixel_threshold=float(np.sort(values[50:100,1])[48]))
        oldparams=read(run/f'parameters_s{seed}.json');oldscores=read(run/f'scores_s{seed}.json')
        for a,j in [('MovingHi',2),('StaticHi',0)]:
            for i in tests:
                oldmap=fuse(whole[i,0],crop[i,j],support[i,j//2],oldparams[a]['whole_iqr'],oldparams[a]['crop_iqr'])
                rebuilt=float(score(top(oldmap),oldmap.max(),oldparams[a]));err=abs(rebuilt-oldscores[i]['scores'][a]);assert err<1e-10
                parity.append(dict(seed=seed,index=i,arm=a,score_error=err))
        save(out/f'parameters_s{seed}.json',p)
        save(out/f'scores_s{seed}.json',[{**r,'seed':seed,'score':float(v[i]),'map_top':float(values[i,0]),'map_max':float(values[i,1])} for i,r in enumerate(idx)])
        assert time.time()-started<1800,'CPU_WALL_CAP';print('sealed seed',seed,flush=True)
    save(out/'control_parity.json',parity)
    save(out/'score_receipt.json',dict(status='SCORES_SEALED',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),plan_sha256=sha(DEST/'plan.json'),parent_score_seal_sha256=sha(run/'score_receipt.json'),artifacts={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},control_parity_checks=len(parity),control_score_max_error=max(r['score_error'] for r in parity),model_forward_calls=0,gpu_used=False,GT_open_calls=0,elapsed_seconds=time.time()-started,route_counts={group:{route:int(sum(r['group']==group and (choice[i]==2)==(route=='moving') for i,r in enumerate(idx))) for route in ['moving','static_fallback']} for group in ['normal_fit','normal_threshold','test']},maps='Reconstructed deterministically from authenticated parent raw maps, route and sealed parameters; no resampled or spliced standardized maps'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['run','anchor','out']:p.add_argument('--'+n,type=Path,required=True)
    main(**vars(p.parse_args()))
