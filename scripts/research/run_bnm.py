"""Strict K-reference BNM pilot; preparation never decodes test masks.

The official detector is replayed against cached frozen features to check every
baseline grid and image score without spending another encoder pass.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['XFORMERS_DISABLED'] = '1'
import numpy as np

ARMS = ['official', 'independent_mean', 'independent_max', 'joint_mean', 'bnm']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)


def read(path):
    return json.loads(Path(path).read_text())


def rgb_hash(rgb):
    return hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()


def prepare(protocol_path, run):
    from PIL import Image
    p = read(protocol_path)
    assert p['arms'] == ARMS
    assert sha(p['split_csv']) == p['split_sha256']
    rows = list(csv.DictReader(Path(p['split_csv']).open()))
    root = Path(p['data_root'])
    samples, refs = [], {}
    for cls in p['classes']:
        train = sorted([r for r in rows if r['object'] == cls and r['split'] == 'train'], key=lambda r: r['image'])
        assert all(r['label'] == 'normal' for r in train)
        refs[cls] = {str(s): [r['image'] for r in train[20+s*4:20+(s+1)*4]] for s in p['seeds']}
        selected = [(r, 'cal') for r in train[:20]]
        for label in ('normal', 'anomaly'):
            candidates = [r for r in rows if r['object'] == cls and r['split'] == 'test' and r['label'] == label]
            candidates.sort(key=lambda r: hashlib.sha256((p['selection_salt']+'|'+r['image']).encode()).hexdigest())
            assert len(candidates) >= 32
            selected.extend((r, 'query') for r in candidates[:32])
        for r, role in selected:
            samples.append(dict(id=r['image'], image=r['image'], class_name=cls, role=role,
                                label=int(r['label'] != 'normal'), mask=r['mask'] or None))
    identities = {}
    for name in sorted({r['image'] for r in samples} | {i for c in refs.values() for v in c.values() for i in v}):
        with Image.open(root/name) as im:
            rgb = np.asarray(im.convert('RGB'))
        identities[name] = dict(sha256=sha(root/name), rgb_sha256=rgb_hash(rgb), native_hw=list(rgb.shape[:2]))
    assert len({v['rgb_sha256'] for v in identities.values()}) == len(identities), 'DUPLICATE_RGB'
    reference_ids = {i for c in refs.values() for v in c.values() for i in v}
    assert reference_ids.isdisjoint(r['image'] for r in samples)
    for r in samples:
        r.update(identities[r['image']])
        r['mask_sha256'] = sha(root/r['mask']) if r['mask'] else None
    assert len(samples) == 168 and len(reference_ids) == 24
    save(run/'cohort.json', dict(samples=samples, references=refs, identities=identities,
         protocol_sha256=sha(protocol_path), planned_forwards=360, gt_masks_decoded=0,
         exposure='historically exposed development; not independent confirmation'))
    print(json.dumps(dict(status='PREPARED', samples=168, references=24, planned_forwards=360)), flush=True)


def match_torch(qd, qm, bd, bm, torch, qchunk=128, bchunk=4096):
    """Exact exhaustive FP32 objectives, streamed over both axes; ties first."""
    result = {k: [] for k in ('deep', 'mid', 'joint_mean', 'bnm', 'bnm_index', 'bnm_active_mid')}
    nd, nm = (bd*bd).sum(1), (bm*bm).sum(1)
    for start in range(0, len(qd), qchunk):
        d, m = qd[start:start+qchunk], qm[start:start+qchunk]
        ddn, dmn = (d*d).sum(1, keepdim=True), (m*m).sum(1, keepdim=True)
        best = torch.full((4, len(d)), float('inf'), device=d.device)
        idx = torch.zeros(len(d), dtype=torch.int64, device=d.device)
        active = torch.zeros(len(d), dtype=torch.bool, device=d.device)
        for off in range(0, len(bd), bchunk):
            dd = ((ddn+nd[None,off:off+bchunk]-2*d@bd[off:off+bchunk].T)*.5).clamp_min(0)
            dm = ((dmn+nm[None,off:off+bchunk]-2*m@bm[off:off+bchunk].T)*.5).clamp_min(0)
            vb, jb = torch.maximum(dd, dm).min(1)
            vals = torch.stack((dd.min(1).values, dm.min(1).values, ((dd+dm)*.5).min(1).values, vb))
            update = vb < best[3]
            idx[update] = jb[update]+off
            ar = torch.arange(len(d), device=d.device)
            active[update] = (dm[ar,jb] >= dd[ar,jb])[update]
            best = torch.minimum(best, vals)
        for i, k in enumerate(('deep', 'mid', 'joint_mean', 'bnm')):
            result[k].append(best[i].cpu().numpy())
        result['bnm_index'].append(idx.cpu().numpy())
        result['bnm_active_mid'].append(active.cpu().numpy())
    return {k: np.concatenate(v) for k, v in result.items()}


def selftest():
    import torch
    rng = np.random.default_rng(189)
    arrays = [rng.normal(size=(n, 7)).astype('float32') for n in (13,13,31,31)]
    arrays = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in arrays]
    qd,qm,bd,bm = arrays
    dd = ((qd[:,None].astype('float64')-bd[None])**2).sum(2)/2
    dm = ((qm[:,None].astype('float64')-bm[None])**2).sum(2)/2
    got = match_torch(*(torch.from_numpy(x) for x in arrays), torch, qchunk=4, bchunk=9)
    expected = dict(deep=dd.min(1), mid=dm.min(1), joint_mean=((dd+dm)/2).min(1), bnm=np.maximum(dd,dm).min(1))
    for k in expected:
        assert np.max(np.abs(got[k]-expected[k])) < 1e-6, k
    assert np.array_equal(got['bnm_index'], np.maximum(dd,dm).argmin(1))
    assert np.all(got['bnm']+1e-6 >= np.maximum(got['deep'],got['mid']))
    assert np.all(got['bnm']+1e-6 >= got['joint_mean'])
    # This counterexample distinguishes all three relevant objectives.
    pair = np.array([[.02,.30],[.22,.04],[.15,.15]])
    assert np.isclose(pair.min(0).mean(),.03)
    assert np.isclose(pair.mean(1).min(),.13)
    assert np.isclose(pair.max(1).min(),.15)
    # Chunk boundaries preserve canonical ties.
    tied = match_torch(*(torch.from_numpy(x) for x in (qd,qm,np.repeat(bd[:1],31,0),np.repeat(bm[:1],31,0))),torch,qchunk=3,bchunk=7)
    assert np.all(tied['bnm_index'] == 0)
    print(json.dumps(dict(status='SELFTEST_PASS', cases=['full_matrix_parity','chunked_ties','minmax_order','distinct_objectives'])))


def infer(protocol_path, run):
    p = read(protocol_path)
    assert p['status'] == 'FROZEN' and p['arms'] == ARMS
    assert sha(__file__) == p['runner_sha256']
    cohort = read(run/'cohort.json')
    assert cohort['protocol_sha256'] == sha(protocol_path)
    assert sha(run/'cohort.json') == p.get('cohort_sha256',sha(run/'cohort.json'))
    root, asset = Path(p['data_root']), Path(p['asset_root'])
    for rel, expected in p['asset_sha256'].items():
        assert sha(asset/rel) == expected, rel
    sys.path.insert(0,str(asset/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model
    import cv2
    import faiss
    import torch
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    model = load_frozen_model('cuda:0',dict(smaller_edge=448))
    from src.utils import augment_image
    from src.post_eval import mean_top1p
    from src.detection import run_anomaly_detection
    save(run/'encoder_claim.json',dict(protocol_sha256=sha(protocol_path),runner_sha256=sha(__file__),cap=p['forward_cap']))
    pred, features = run/'predictions', run/'features'
    pred.mkdir(); features.mkdir(); (run/'banks').mkdir()
    start = time.monotonic()
    count = 0
    encoder_times, records, bank_records, feature_records, parity, costs = [], [], [], [], [], []
    cache_by_rgb = {}
    torch.cuda.reset_peak_memory_stats()

    def guard():
        assert time.monotonic()-start < p['gpu_seconds'], 'WALL_BUDGET'
        assert torch.cuda.max_memory_allocated() < p['gpu_bytes'], 'MEMORY_BUDGET'

    def reserve(reason):
        nonlocal count
        guard(); assert count < p['forward_cap'], 'FORWARD_BUDGET'
        count += 1
        with (run/'forward_ledger.jsonl').open('a') as f:
            f.write(json.dumps(dict(number=count,reason=reason))+'\n');f.flush();os.fsync(f.fileno())

    def extract(rgb, reason, check=False):
        t, grid = model.prepare_image(rgb)
        reserve(reason)
        torch.cuda.synchronize(); ts=time.monotonic()
        with torch.inference_mode():
            layers=model.model.get_intermediate_layers(t.unsqueeze(0).cuda(),n=[5,11],norm=True)
        torch.cuda.synchronize(); elapsed=time.monotonic()-ts
        mid, deep=(x[0].cpu().numpy() for x in layers)
        encoder_times.append(elapsed)
        assert mid.shape == deep.shape == (int(np.prod(grid)),384)
        if check:
            reserve('official_api_parity|'+reason)
            legacy=model.extract_features(t)
            err=float(np.max(np.abs(legacy-deep)))
            assert err<=2e-5
            parity.append(dict(kind='official_feature_api',image=reason,error=err))
        nm,nd=mid.copy(),deep.copy()
        faiss.normalize_L2(nm);faiss.normalize_L2(nd)
        assert np.isfinite(nm).all() and np.isfinite(nd).all()
        key=hashlib.sha256(reason.encode()).hexdigest()[:24]
        path=features/(key+'.npz')
        np.savez(path,mid=nm,deep=nd,raw_deep=deep,grid_hw=np.array(grid),native_hw=np.array(rgb.shape[:2]))
        feature_records.append(dict(reason=reason,file=str(path.relative_to(run)),sha256=sha(path)))
        cache_by_rgb[rgb_hash(rgb)]=path
        return nm,nd,deep,grid,path,elapsed

    def load_rgb(name):
        assert sha(root/name)==cohort['identities'][name]['sha256']
        return cv2.cvtColor(cv2.imread(str(root/name)),cv2.COLOR_BGR2RGB)

    for cls in p['classes']:
        reference_cache={}
        for name in sorted({i for v in cohort['references'][cls].values() for i in v}):
            im=load_rgb(name)
            augmented=augment_image(im)
            assert len(augmented)==8
            for angle, rgb in zip(range(0,360,45),augmented):
                nm,nd,_,grid,path,_=extract(rgb,'reference|'+name+'|'+str(angle))
                reference_cache[name,angle]=(nm,nd,str(path.relative_to(run)))
        banks={}
        for seed in p['seeds']:
            order=[(i,a) for i in cohort['references'][cls][str(seed)] for a in range(0,360,45)]
            bm=np.concatenate([reference_cache[k][0] for k in order])
            bd=np.concatenate([reference_cache[k][1] for k in order])
            path=run/'banks'/f'{cls}_{seed}.npz';np.savez(path,mid=bm,deep=bd)
            idxd,idxm=faiss.IndexFlatL2(384),faiss.IndexFlatL2(384)
            idxd.add(bd);idxm.add(bm)
            banks[seed]=(idxd,idxm,torch.from_numpy(bd).cuda(),torch.from_numpy(bm).cuda())
            bank_records.append(dict(class_name=cls,seed=seed,file=str(path.relative_to(run)),sha256=sha(path),rows=len(bd),
                                     blocks=[dict(image=k[0],angle=k[1],feature_file=reference_cache[k][2]) for k in order]))
        del reference_cache
        rows=sorted([r for r in cohort['samples'] if r['class_name']==cls],key=lambda r:(r['role']!='cal',r['image']))
        for row_no,row in enumerate(rows):
            ts=time.monotonic(); im=load_rgb(row['image'])
            nm,nd,raw,grid,feature_path,enc=extract(im,row['image'],check=row_no<2)
            np.random.seed(0)
            keep=np.asarray(model.compute_background_mask(raw,grid,threshold=10,masking_type=True),bool)
            assert keep.shape==(len(nd),) and keep.sum()>0
            for seed in p['seeds']:
                idxd,idxm,bd,bm=banks[seed]
                t0=time.monotonic(); dd=idxd.search(nd[keep].copy(),1)[0][:,0]/2
                official_seconds=time.monotonic()-t0
                dm=idxm.search(nm[keep].copy(),1)[0][:,0]/2
                torch.cuda.synchronize(); t0=time.monotonic()
                with torch.inference_mode():
                    got=match_torch(torch.from_numpy(nd[keep]).cuda(),torch.from_numpy(nm[keep]).cuda(),bd,bm,torch)
                torch.cuda.synchronize(); match_seconds=time.monotonic()-t0
                error=max(float(np.max(np.abs(got['deep']-dd))),float(np.max(np.abs(got['mid']-dm))))
                assert error<=2e-5, ('FAISS_PARITY',error)
                assert np.all(got['bnm']+2e-5>=np.maximum(dd,dm))
                assert np.all(got['bnm']+2e-5>=got['joint_mean'])
                grids=np.zeros((5,len(nd)),dtype=np.float64)
                for k,value in enumerate((dd,(dd+dm)*.5,np.maximum(dd,dm),got['joint_mean'],got['bnm'])):
                    grids[k,keep]=value
                scores=np.array([mean_top1p(v) for v in grids],dtype=np.float64)
                name=hashlib.sha256((row['image']+'|'+str(seed)).encode()).hexdigest()[:24]+'.npz'
                path=pred/name
                np.savez_compressed(path,grid_scores=grids.reshape((5,*grid)),image_scores=scores,
                                    native_hw=np.array(im.shape[:2]),grid_hw=np.array(grid),keep=keep,
                                    bnm_index=got['bnm_index'],bnm_active_mid=got['bnm_active_mid'])
                records.append(dict(id=row['id'],image=row['image'],class_name=cls,role=row['role'],label=row['label'],mask=row['mask'],
                    mask_sha256=row['mask_sha256'],seed=seed,file=name,sha256=sha(path),feature_file=str(feature_path.relative_to(run)),
                    faiss_error=error,keep_count=int(keep.sum()),bnm_mid_dominance=float(got['bnm_active_mid'].mean())))
                costs.append(dict(class_name=cls,seed=seed,id=row['id'],role=row['role'],encoder_seconds=enc,
                                  official_search_seconds=official_seconds,shared_five_arm_search_seconds=match_seconds))
                guard()
            if row_no%10==0:
                print(json.dumps(dict(class_name=cls,completed=row_no+1,total=len(rows),forwards=count,seconds=time.monotonic()-start)),flush=True)
        del banks
        torch.cuda.empty_cache()

    # Replay the unchanged official detector on exactly these images/references.
    # Feature reads and deterministic PCA are substituted, not its scoring code.
    ds=run/'official_replay_data'; ds.mkdir()
    for cls in p['classes']:
        for sub in ('train/good','test/good','test/bad'):
            (ds/cls/sub).mkdir(parents=True)
        for name in sorted({i for v in cohort['references'][cls].values() for i in v}):
            (ds/cls/'train/good'/Path(name).name).symlink_to(root/name)
        for row in (r for r in cohort['samples'] if r['class_name']==cls):
            sub='bad' if row['label'] else 'good'
            (ds/cls/'test'/sub/Path(row['image']).name).symlink_to(root/row['image'])

    class CachedOfficial:
        def prepare_image(self,rgb):
            self.path=cache_by_rgb[rgb_hash(rgb)]
            return model.prepare_image(rgb)
        def extract_features(self,tensor):
            with np.load(self.path) as z:
                return z['raw_deep'].copy()
        def compute_background_mask(self,*args,**kwargs):
            np.random.seed(0)
            return model.compute_background_mask(*args,**kwargs)

    wrapper=CachedOfficial()
    for cls in p['classes']:
        for seed in p['seeds']:
            guard()
            dest=run/'official_replay'
            scores,_,_=run_anomaly_detection(wrapper,cls,str(ds),4,{cls:['bad']},str(dest),save_examples=False,
                masking=True,mask_ref_images=False,rotation=True,faiss_on_cpu=True,seed=seed,save_patch_dists=True,save_tiffs=False)
            for rec in (r for r in records if r['class_name']==cls and r['seed']==seed):
                typ='bad' if rec['label'] else 'good'; filename=Path(rec['image']).name
                other=np.load(dest/'anomaly_maps'/f'seed={seed}'/cls/'test'/typ/(Path(filename).stem+'.npy'))
                with np.load(pred/rec['file']) as z:
                    ge=float(np.max(np.abs(other-z['grid_scores'][0])))
                    se=abs(float(scores[typ+'/'+filename])-float(z['image_scores'][0]))
                assert ge<=2e-6 and se<=2e-6, ('OFFICIAL_REPLAY',rec['id'],ge,se)
                parity.append(dict(kind='official_detector_replay',id=rec['id'],seed=seed,grid_error=ge,score_error=se))
            guard()
    guard()
    save(run/'feature_manifest.json',feature_records)
    save(run/'bank_manifest.json',bank_records)
    save(pred/'manifest.json',records)
    save(run/'parity.json',parity)
    save(run/'costs.json',costs)
    save(run/'execution.json',dict(status='COMPLETE_PREDICTIONS',forwards=count,training_updates=0,gt_masks_decoded=0,
         elapsed_seconds=time.monotonic()-start,encoder_seconds=sum(encoder_times),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
         gpu_name=torch.cuda.get_device_name(0),shared=True,official_replays=sum(x['kind']=='official_detector_replay' for x in parity),
         note='Shared all-arm matching times are not standalone method latency. No efficiency claim.'))
    save(run/'prediction_seal.json',dict(protocol_sha256=sha(protocol_path),cohort_sha256=sha(run/'cohort.json'),
         manifest_sha256=sha(pred/'manifest.json'),feature_manifest_sha256=sha(run/'feature_manifest.json'),
         bank_manifest_sha256=sha(run/'bank_manifest.json'),parity_sha256=sha(run/'parity.json'),gt_masks_decoded=0))
    print(json.dumps(dict(status='SEALED',forwards=count,records=len(records))),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['prepare','selftest','infer'])
    a.add_argument('--protocol',type=Path);a.add_argument('--run',type=Path)
    args=a.parse_args()
    if args.stage=='selftest':selftest()
    elif args.stage=='prepare':prepare(args.protocol,args.run)
    else:
        try:
            infer(args.protocol,args.run)
        except Exception as exc:
            import traceback
            failure=args.run/'failure.json'
            ledger=args.run/'forward_ledger.jsonl'
            if not failure.exists():
                save(failure,dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),
                     forward_reservations=len(ledger.read_text().splitlines()) if ledger.exists() else 0,
                     policy='Preserve partial outputs; no automatic encoder restart'))
            raise
