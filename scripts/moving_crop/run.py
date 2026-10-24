"""Frozen chewinggum development experiment. Producer never opens labels or GT."""
import os
os.environ.update(PYTHONDONTWRITEBYTECODE='1',XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import sys,time,json,subprocess,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from scripts.moving_crop.geometry_v2 import ROOT,locate_center,boxes,views,stitch,fuse
from scripts.crop_boundary_server_v2.rebuild_cache import acquire_gpu_lock
ENTRY=ROOT/'research/outputs/p3_crop_boundary_v1/moving_v1'
OLD=ROOT/'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1'
sys.path.insert(0,str(OLD))
import pilot_core as core
from geometry import stress_rgb
read,save,sha=core.read,core.save,core.sha
SEEDS=(17,29,43)
ARMS=('StaticHi','StaticLo','MovingHi','MovingLo')
def main(assets,anchor,out):
    assert not out.exists(),'OUTPUT_EXISTS'
    plan=read(ENTRY/'experiment_plan.json')
    for rel,h in plan['source_sha256'].items():assert sha(ROOT/rel)==h,rel
    for rel,h in plan['input_sha256'].items():assert sha(ROOT/rel)==h,rel
    for rel in ['scripts/moving_crop/run.py','research/outputs/p3_crop_boundary_v1/moving_v1/experiment_plan.json']:
        assert subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)==(ROOT/rel).read_bytes(),'UNCOMMITTED'
    qual=read(ENTRY/'qualification.json');assert qual['status']=='READY_FOR_SCOPED_DEVELOPMENT_RUN'
    gpu=os.environ['CUDA_VISIBLE_DEVICES'];lock=acquire_gpu_lock(gpu)
    manifest=read(assets/'manifest.json');spec=manifest['classes']['chewinggum']
    oldgroups={};auth=read(ENTRY.parent/'member_b/server_v2/cache_audit/receipt.json')
    for seed in SEEDS:
        folder=anchor/'groups'/f'chewinggum_s{seed}';r=read(folder/'score_receipt.json')
        pin=read(ENTRY.parent/'member_b/server_v2/rebuild_results/rebuild_receipt.json')['groups'][f'chewinggum_s{seed}']
        assert sha(folder/'score_receipt.json')==pin
        for n,h in r['artifacts'].items():assert sha(folder/n)==h,n
        oldgroups[seed]=(folder,np.load(folder/'rawmaps.npy',mmap_mode='r'),read(folder/'index.json'))
    index=oldgroups[17][2]
    assert len(index)==700 and all([r['image'],r['condition'],r['group']]==[s['image'],s['condition'],s['group']] for seed in SEEDS for r,s in zip(index,oldgroups[seed][2]))
    for image in sorted(set(r['image'] for r in index)|set(sum(spec['references'].values(),[]))):
        # Every source encoded byte is authenticated by the frozen asset inventory below.
        assert (assets/'rgb'/image).is_file()
    inventory=read(OLD/'assets_inventory.json') if (OLD/'assets_inventory.json').exists() else None
    # The immutable source manifest/protocol pins all asset hashes, including official source/weight.
    historical=read(OLD/'protocol.json')['input_files']
    needed=set(['assets/manifest.json'])|{'assets/rgb/'+i for i in set(r['image'] for r in index)|set(sum(spec['references'].values(),[]))}
    needed|={n for n in historical if n.startswith(('assets/weights/','assets/third_party/'))}
    for n in sorted(needed):assert sha(assets/n.removeprefix('assets/'))==historical[n],n
    out.mkdir(parents=True);(out/'assets').symlink_to(assets.resolve(),target_is_directory=True);core.ROOT=out
    started=time.time();model,snapshot=core.setup()
    import torch,cv2
    torch.set_num_threads(2)
    fixed=read(ENTRY/'geometry_v2_receipt.json')['fixed_center']
    def rgb(image,condition='clean'):
        return stress_rgb(np.asarray(Image.open(assets/'rgb'/image).convert('RGB')),condition)
    def encode_views(source,mode):
        c,why=locate_center(source) if mode=='moving' else (fixed,[])
        b=boxes(c,(source.shape[1],source.shape[0])) if c is not None else None
        if why or b is None:return None,b,why or ['out_of_bounds']
        return views(source,b),b,[]
    # Exact model feature parity at two normal-fit images before new test inference.
    with np.load(assets/'parity.npz') as pp:
        feature_ids=pp['images'].tolist();expected=pp['features'];chosen=[i for i,x in enumerate(feature_ids) if x.startswith('chewinggum/')]
        parity=[]
        for i in chosen:
            im=Image.fromarray(rgb(feature_ids[i])).resize((448,448),Image.Resampling.BILINEAR)
            got=core.encode(model,[np.asarray(im)])[0];ref=expected[i]/np.linalg.norm(expected[i],axis=-1,keepdims=True)
            err=float(np.max(np.abs(got-ref)));assert err<2e-5;parity.append(err)
        assert chosen
    ref_features={};forwards=len(chosen)
    for image in sorted(set(sum(spec['references'].values(),[]))):
        source=rgb(image);v=[]
        for mode in ('static','moving'):
            vv,_,why=encode_views(source,mode);assert not why,('REFERENCE_REJECTED',image)
            for branch in (0,1):
                branch_views=[]
                for angle in range(0,360,45):
                    mat=cv2.getRotationMatrix2D((224,224),angle,1.)
                    branch_views.extend(x if angle==0 else cv2.warpAffine(x,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for x in vv[4*branch:4*branch+4])
                v.append(core.encode(model,branch_views).reshape(-1,384));forwards+=32
        ref_features[image]=v
    banks={seed:[torch.from_numpy(np.concatenate([ref_features[i][j] for i in spec['references'][str(seed)]])).cuda() for j in range(4)] for seed in SEEDS}
    del ref_features
    raw={seed:np.lib.format.open_memmap(out/f'crop_s{seed}.npy',mode='w+',dtype=np.float32,shape=(700,4,448,448)) for seed in SEEDS}
    support=np.lib.format.open_memmap(out/'support.npy',mode='w+',dtype=np.bool_,shape=(700,2,448,448));geo=[];times=[]
    def process(i):
        nonlocal forwards
        row=index[i];source=rgb(row['image'],row['condition']);t=time.time();gr=[]
        for mi,mode in enumerate(('static','moving')):
            vv,b,why=encode_views(source,mode);gr.append(dict(mode=mode,boxes=b,reasons=why))
            if why:
                support[i,mi]=False
                for seed in SEEDS:raw[seed][i,mi*2:mi*2+2]=0
                continue
            features=core.encode(model,vv);forwards+=8
            for seed in SEEDS:
                for branch in range(2):
                    d=core.match(features[branch*4:branch*4+4],banks[seed][mi*2+branch]);a,s=stitch(d,b,(source.shape[1],source.shape[0]));raw[seed][i,mi*2+branch]=a;support[i,mi]=s
        geo.append(dict(index=i,image=row['image'],condition=row['condition'],geometry=gr));times.append(time.time()-t)
        assert time.time()-started<3600,'WALL_BUDGET'
        if i%25==0:save(out/'progress.json',dict(index=i,total=700,forwards=forwards,elapsed_seconds=time.time()-started));print(i,forwards,flush=True)
    # 100 clean normals are scored first. Cost gate excludes GT and all test encoding.
    assert all(r['group'] in ('normal_fit','normal_threshold') for r in index[:100])
    for i in range(100):process(i)
    estimate=(time.time()-started)+600*float(np.mean(times))
    assert estimate*1.5<3600,('BUDGET_BLOCKED',estimate)
    save(out/'normal_gate.json',dict(status='PASS',normal_rows=100,feature_parity_max=max(parity),test_forward_calls=0,estimated_total_seconds=estimate,conservative_1p5=estimate*1.5))
    for i in range(100,700):process(i)
    for a in raw.values():a.flush()
    support.flush();del banks,model;torch.cuda.empty_cache()
    save(out/'geometry.json',geo);save(out/'index.json',index)
    # Calibration rules are fixed: clean fit50, rank49 on distinct clean threshold50.
    for seed in SEEDS:
        whole=oldgroups[seed][1][:,0];wscale=core.fit([core.top(a) for a in whole[:50]])['iqr'];params={};scores=[]
        scalars=np.zeros((700,4,2))
        for j,arm in enumerate(ARMS):
            # Include whole-only fallback in the final score calibration; scale learning uses all50 crop arrays.
            cscale=core.fit([core.top(raw[seed][i,j]) for i in range(50)])['iqr']
            for i in range(700):
                a=fuse(whole[i],raw[seed][i,j],support[i,j//2],wscale,cscale)
                scalars[i,j]=core.top(a),float(a.max())
            top=core.fit(scalars[:50,j,0]);mx=core.fit(scalars[:50,j,1]);v=np.maximum(core.z(scalars[:,j,0],top),core.z(scalars[:,j,1],mx));tau=float(np.sort(v[50:100])[48])
            # Independent per-image normal max threshold for pixel masks, frozen before test evaluation.
            pt=float(np.sort(scalars[50:100,j,1])[48])
            params[arm]=dict(whole_iqr=wscale,crop_iqr=cscale,top=top,max=mx,threshold=tau,pixel_threshold=pt)
            scores.append(v)
        save(out/f'parameters_s{seed}.json',params)
        save(out/f'scores_s{seed}.json',[dict(image=r['image'],condition=r['condition'],group=r['group'],scores={a:float(scores[j][i]) for j,a in enumerate(ARMS)}) for i,r in enumerate(index)])
    artifacts={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in ('progress.json','score_receipt.json')}
    save(out/'score_receipt.json',dict(status='SCORES_SEALED',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),plan_sha256=sha(ENTRY/'experiment_plan.json'),artifacts=artifacts,new_forward_images=forwards,max_allowed_forward_images=12740,elapsed_seconds=time.time()-started,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),resources_before=snapshot,resources_after=core.resource(),normal_queries=100,test_queries=600,training_updates=0))
    assert forwards<=12740
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--anchor',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();main(a.assets,a.anchor,a.out)
