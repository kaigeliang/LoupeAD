#!/usr/bin/env python3
"""Frozen normal-context pilot. Test masks are never decoded by this producer."""
from __future__ import annotations
# This narrowly corrected producer retains the original frozen producer unchanged.
# Original attempt: a9b913c / run_normal_context.py. Only standard-vs-conditioned
# SDPA backend scope and runtime provenance differ; see backend_protocol.json.
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['XFORMERS_DISABLED'] = '1'
import numpy as np

ARMS = ['official', 'independent_mean', 'self_only', 'shuffled_value', 'normal_context']
NEW_ARMS = ARMS[2:]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)


def tensor_sha(t):
    a = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()


def top1(a):
    a = np.asarray(a).ravel()
    k = max(1, int(len(a)*.01))
    return float(np.sort(a)[-k:].mean())


def match(q, b, torch):
    """Exhaustive squared L2 / 2 on unit descriptors; no approximate index."""
    values = []
    bn = (b*b).sum(1)
    for start in range(0, len(q), 128):
        x = torch.from_numpy(q[start:start+128]).to(b.device)
        xn = (x*x).sum(1, keepdim=True)
        best = torch.full((len(x),), float('inf'), device=b.device)
        for off in range(0, len(b), 4096):
            d = ((xn+bn[None,off:off+4096]-2*x@b[off:off+4096].T)*.5).clamp_min(0)
            best = torch.minimum(best, d.min(1).values)
        values.append(best.cpu().numpy())
    return np.concatenate(values)


def verify_failed_attempt(p):
    correction = p['correction']
    original = Path(correction['original_run'])
    assert sha(original/'protocol.json') == correction['original_protocol_sha256']
    assert sha(original/'failure.json') == correction['original_failure_sha256']
    assert sha(original/'forward_ledger.jsonl') == correction['original_ledger_sha256']
    rows = [json.loads(line) for line in (original/'forward_ledger.jsonl').read_text().splitlines()]
    assert len(rows) == p['prior_failed_forwards'] == 4
    assert all(row['reason'] == 'context_standard|capsules|0' for row in rows)
    assert not (original/'prediction_seal.json').exists()
    assert read(original/'pipeline_status.json')['status'] == 'FAILED'
    assert p['forward_cap'] + p['prior_failed_forwards'] == p['overall_forward_cap'] == 2200


def prepare(protocol_path, run):
    p = read(protocol_path)
    verify_failed_attempt(p)
    assert p['status'] == 'FROZEN' and p['arms'] == ARMS
    source = Path(p['source_run'])
    verified = {}
    for name, expected in p['parent_hashes'].items():
        assert sha(source/name) == expected, name
        verified[name] = expected
    old = read(source/'cohort.json')
    assert len(old['samples']) == 168
    assert set(old['references']) == set(p['classes'])
    refs = {i for c in old['references'].values() for v in c.values() for i in v}
    assert len(refs) == 24 and refs.isdisjoint(r['image'] for r in old['samples'])
    for name, identity in old['identities'].items():
        assert sha(Path(p['data_root'])/name) == identity['sha256'], name
    for name in ('feature_manifest.json', 'bank_manifest.json', 'predictions/manifest.json'):
        for item in read(source/name):
            path = source/item['file'] if name != 'predictions/manifest.json' else source/'predictions'/item['file']
            assert sha(path) == item['sha256'], str(path)
    assert not (run/'cohort.json').exists()
    shutil.copyfile(source/'cohort.json',run/'cohort.json')
    save(run/'input_verification.json', dict(parent_hashes=verified, identity_count=len(old['identities']),
         feature_files=360, bank_files=6, inherited_predictions=504, gt_masks_decoded=0))
    print(json.dumps(dict(status='PREPARED', samples=168, references=24)), flush=True)


def infer(protocol_path, run):
    p = read(protocol_path)
    verify_failed_attempt(p)
    assert p['status'] == 'FROZEN' and p['arms'] == ARMS
    for name, expected in p['code_sha256'].items():
        assert sha(Path(__file__).parent/name) == expected, name
    cohort = read(run/'cohort.json')
    assert cohort['protocol_sha256'] == p['parent_hashes']['protocol.json']
    assert sha(run/'cohort.json') == p['parent_hashes']['cohort.json']
    source, asset, root = map(Path, (p['source_run'], p['asset_root'], p['data_root']))
    for name, expected in p['parent_hashes'].items():
        assert sha(source/name) == expected, name
    for name, expected in p['asset_sha256'].items():
        assert sha(asset/name) == expected, name
    import cv2
    import faiss
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from normal_context_encoder import FixedNormalContextEncoder, ContextCache
    sys.path.insert(0, str(asset/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
        standard_sdpa_flags=dict(flash=torch.backends.cuda.flash_sdp_enabled(),
            memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
            math=torch.backends.cuda.math_sdp_enabled(),
            cudnn=getattr(torch.backends.cuda,'cudnn_sdp_enabled',lambda:None)()),
        conditioned_sdpa='MATH_ONLY', standard_kernel='automatic dispatch; exact selected kernel not profiled')
    wrapper = load_frozen_model('cuda:0', dict(smaller_edge=448))
    from src.utils import augment_image
    wrapper.model.eval().requires_grad_(False)
    encoder = FixedNormalContextEncoder(wrapper.model, shuffle_seed=p['shuffle_seed'])
    for name in ('predictions', 'features', 'banks', 'contexts', 'probes'):
        (run/name).mkdir()
    start = time.monotonic()
    count = 0
    events, features, banks, contexts, records, checks, costs = [], [], [], [], [], [], []
    old_records = {(r['image'],r['seed']):r for r in read(source/'predictions/manifest.json')}
    old_features = {r['reason']:r for r in read(source/'feature_manifest.json')}
    self_cache = {}
    torch.cuda.reset_peak_memory_stats()

    def event(kind, **kwargs):
        obj = dict(event=kind, elapsed_seconds=time.monotonic()-start, **kwargs)
        events.append(obj)
        with (run/'events.jsonl').open('a') as f:
            f.write(json.dumps(obj)+'\n'); f.flush(); os.fsync(f.fileno())

    def guard():
        assert time.monotonic()-start < p['gpu_seconds'], 'WALL_BUDGET'
        assert torch.cuda.max_memory_allocated() < p['gpu_bytes'], 'MEMORY_BUDGET'

    def reserve(reason, n=1):
        nonlocal count
        guard()
        assert count+n <= p['forward_cap'], 'FORWARD_BUDGET'
        for _ in range(n):
            count += 1
            with (run/'forward_ledger.jsonl').open('a') as f:
                f.write(json.dumps(dict(number=count, reason=reason))+'\n'); f.flush(); os.fsync(f.fileno())

    def load_rgb(name):
        assert sha(root/name) == cohort['identities'][name]['sha256']
        return cv2.cvtColor(cv2.imread(str(root/name)), cv2.COLOR_BGR2RGB)

    def tensor(rgb):
        t, grid = wrapper.prepare_image(rgb)
        return t.unsqueeze(0).cuda(), tuple(grid)

    def unit(raw):
        a = np.asarray(raw, dtype=np.float32).copy()
        assert np.isfinite(a).all() and np.min(np.linalg.norm(a,axis=1)) > 1e-8
        faiss.normalize_L2(a)
        return a

    def forward(t, mode, context, reason):
        reserve(reason)
        torch.cuda.synchronize(); ts=time.monotonic()
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            out = encoder.encode(t, mode=mode, context=context)
        torch.cuda.synchronize()
        return out[0].cpu().numpy(), time.monotonic()-ts

    def feature(t, grid, mode, context, row, seed, angle=None):
        key = (row['image'], angle)
        if mode == 'self_only' and key in self_cache:
            return self_cache[key]
        raw, elapsed = forward(t, mode, context, f"{row['role']}|{mode}|{row['image']}|{seed}|{angle}")
        a = unit(raw)
        assert a.shape == (int(np.prod(grid)),384)
        identifier = f"{mode}|{row['image']}|{seed if mode!='self_only' else 'shared'}|{angle}"
        rel = 'features/'+hashlib.sha256(identifier.encode()).hexdigest()[:24]+'.npz'
        np.savez(run/rel, unit=a, raw=raw, grid_hw=np.array(grid))
        features.append(dict(file=rel,sha256=sha(run/rel),arm=mode,role=row['role'],id=row['image'],
            image=row['image'],class_name=row['class_name'],seed=seed if mode!='self_only' else None,angle=angle))
        result = (a, raw, rel, elapsed)
        if mode == 'self_only':
            self_cache[key] = result
        return result

    state_before = {k:tensor_sha(v) for k,v in wrapper.model.state_dict().items()}
    event('REFERENCE_STAGE_START', gt_masks_decoded=0)
    for cls in p['classes']:
        for seed in p['seeds']:
            ids = cohort['references'][cls][str(seed)]
            images = [tensor(load_rgb(i))[0] for i in ids]
            reserve(f'context_standard|{cls}|{seed}',len(ids))
            with torch.inference_mode():
                context = encoder.capture_context(images, reference_ids=ids)
            for name, raw in zip(ids, context.standard_ref_features):
                old = old_features['reference|'+name+'|0']
                with np.load(source/old['file']) as z:
                    err = float(np.max(np.abs(raw[0].cpu().numpy()-z['raw_deep'])))
                assert err <= p['raw_feature_tolerance'], ('CONTEXT_STANDARD_PARITY',err)
                checks.append(dict(kind='standard_reference',image=name,seed=seed,max_abs=err))
            reserve(f'manual_standard_parity|{cls}|{seed}')
            with torch.inference_mode():
                manual = encoder.manual_standard(images[0])
            error = float((manual-context.standard_ref_features[0]).abs().max())
            assert error <= p['raw_feature_tolerance']
            checks.append(dict(kind='manual_standard',class_name=cls,seed=seed,max_abs=error))
            rel = f'contexts/{cls}_{seed}.pt'
            state = context.to_state()
            torch.save(state, run/rel)
            metadata = context.metadata()
            contexts.append(dict(class_name=cls,seed=seed,file=rel,sha256=sha(run/rel),
                reference_ids=ids,angles=[0]*4,metadata=metadata))
            chunks = {arm:[] for arm in NEW_ARMS}
            blocks = []
            for name in ids:
                for angle, rgb in zip(range(0,360,45), augment_image(load_rgb(name))):
                    t, grid = tensor(rgb)
                    files = {}
                    for arm in NEW_ARMS:
                        a,raw,relf,_ = feature(t,grid,arm,context,dict(image=name,role='reference',class_name=cls),seed,angle)
                        chunks[arm].append(a); files[arm]=relf
                    blocks.append(dict(image=name,angle=angle,rows=int(np.prod(grid)),feature_files=files))
            relb = f'banks/{cls}_{seed}.npz'
            arrays = {arm:np.concatenate(parts) for arm,parts in chunks.items()}
            np.savez(run/relb,**arrays)
            banks.append(dict(class_name=cls,seed=seed,file=relb,sha256=sha(run/relb),rows=len(arrays[NEW_ARMS[0]]),blocks=blocks))
            event('REFERENCE_GROUP_COMPLETE',class_name=cls,seed=seed,forwards=count)
            del context, images, chunks, arrays
            torch.cuda.empty_cache()
    save(run/'context_manifest.json',contexts)
    save(run/'bank_manifest.json',banks)
    save(run/'context_seal.json',dict(protocol_sha256=sha(protocol_path),context_manifest_sha256=sha(run/'context_manifest.json'),
        bank_manifest_sha256=sha(run/'bank_manifest.json'),gt_masks_decoded=0,query_forwards=0,calibration_forwards=0,
        completed_forward_reservations=count))
    event('CONTEXT_SEALED',sha256=sha(run/'context_seal.json'))

    for cls in p['classes']:
        rows = sorted([r for r in cohort['samples'] if r['class_name']==cls],key=lambda r:(r['role']!='cal',r['image']))
        for seed in p['seeds']:
            context_item = next(c for c in contexts if c['class_name']==cls and c['seed']==seed)
            context = ContextCache.from_state(torch.load(run/context_item['file'],map_location='cpu',weights_only=True),device='cuda:0')
            bank_item = next(b for b in banks if b['class_name']==cls and b['seed']==seed)
            with np.load(run/bank_item['file']) as z:
                gpu_banks = {a:torch.from_numpy(z[a]).cuda() for a in NEW_ARMS}
            for ri,row in enumerate(rows):
                t,grid = tensor(load_rgb(row['image']))
                old = old_records[row['image'],seed]
                assert sha(source/'predictions'/old['file']) == old['sha256']
                with np.load(source/'predictions'/old['file']) as z:
                    maps = np.zeros((len(ARMS),*grid),dtype=np.float64)
                    maps[:2] = z['grid_scores'][:2]
                    keep = z['keep'].astype(bool)
                    scores = np.zeros(len(ARMS),dtype=np.float64); scores[:2]=z['image_scores'][:2]
                    native_hw=z['native_hw'].copy()
                files={}
                for ai,arm in enumerate(NEW_ARMS,2):
                    a,raw,relf,enc=feature(t,grid,arm,context,row,seed)
                    torch.cuda.synchronize(); ts=time.monotonic()
                    distances=match(a[keep],gpu_banks[arm],torch)
                    torch.cuda.synchronize(); matching=time.monotonic()-ts
                    maps[ai].ravel()[keep]=distances
                    scores[ai]=top1(maps[ai]); files[arm]=relf
                    costs.append(dict(class_name=cls,seed=seed,id=row['id'],role=row['role'],arm=arm,
                        encoder_seconds=enc,matching_seconds=matching,includes_official_mask_encoder=False,
                        note='Component cost, not standalone end-to-end latency'))
                name=old['file']; path=run/'predictions'/name
                np.savez_compressed(path,grid_scores=maps,image_scores=scores,native_hw=native_hw,grid_hw=np.array(grid),keep=keep)
                records.append({**{k:row[k] for k in ('id','image','class_name','role','label','mask','mask_sha256')},
                    'seed':seed,'file':name,'sha256':sha(path),'feature_files':files,'inherited_prediction_sha256':old['sha256']})
                guard()
                if ri%20==0:
                    print(json.dumps(dict(stage='predict',class_name=cls,seed=seed,completed=ri+1,total=len(rows),forwards=count,
                        seconds=time.monotonic()-start)),flush=True)
            # Fixed normal, location, and interventions; no masks/GT guide selection.
            row=min((r for r in rows if r['role']=='query' and r['label']==0),key=lambda r:r['image'])
            t,grid=tensor(load_rgb(row['image']))
            cy,cx=grid[0]//2,grid[1]//2
            mean=torch.tensor([.485,.456,.406],device=t.device)[None,:,None,None]
            std=torch.tensor([.229,.224,.225],device=t.device)[None,:,None,None]
            remote=((t*std+mean)*.85-mean)/std
            remote[:,:,14*(cy-4):14*(cy+5),14*(cx-4):14*(cx+5)]=t[:,:,14*(cy-4):14*(cy+5),14*(cx-4):14*(cx+5)]
            local=t.clone()
            local[:,:,14*cy+6:14*cy+8,14*cx:14*(cx+1)]-=32/(255*std)
            both=remote.clone()
            both[:,:,14*(cy-4):14*(cy+5),14*(cx-4):14*(cx+5)]=local[:,:,14*(cy-4):14*(cy+5),14*(cx-4):14*(cx+5)]
            probe={'input_locality_exact':bool(torch.equal(t[:,:,14*cy:14*(cy+1),14*cx:14*(cx+1)],remote[:,:,14*cy:14*(cy+1),14*cx:14*(cx+1)])),
                   'edited_input_locality_exact':bool(torch.equal(local[:,:,14*cy:14*(cy+1),14*cx:14*(cx+1)],both[:,:,14*cy:14*(cy+1),14*cx:14*(cx+1)]))}
            assert probe['input_locality_exact'] and probe['edited_input_locality_exact']
            for arm in ['official',*NEW_ARMS]:
                if arm=='official':
                    with np.load(source/old_features[row['image']]['file']) as z: clean=z['raw_deep'].copy()
                else:
                    rec=next(r for r in records if r['image']==row['image'] and r['seed']==seed)
                    with np.load(run/rec['feature_files'][arm]) as z: clean=z['raw'].copy()
                altered=[]
                for label,inp in [('remote',remote),('local',local),('both',both)]:
                    if arm=='official':
                        reserve(f'probe|{cls}|{seed}|official|{label}')
                        with torch.inference_mode(): out=wrapper.model.get_intermediate_layers(inp,n=1,norm=True)[0][0].cpu().numpy()
                    else: out,_=forward(inp,arm,context,f'probe|{cls}|{seed}|{arm}|{label}')
                    altered.append(out)
                idx=cy*grid[1]+cx
                relp=f'probes/{cls}_{seed}_{arm}.npz'
                np.savez(run/relp,clean=clean[idx],remote=altered[0][idx],local=altered[1][idx],both=altered[2][idx])
                drift=float(np.max(np.abs(clean[idx]-altered[0][idx])))
                pairdrift=float(np.max(np.abs(altered[1][idx]-altered[2][idx])))
                if arm!='official': assert max(drift,pairdrift)<=p['raw_feature_tolerance'],('LOCALITY',arm,drift,pairdrift)
                checks.append(dict(kind='locality',class_name=cls,seed=seed,arm=arm,image=row['image'],patch=[cy,cx],
                    file=relp,sha256=sha(run/relp),max_abs=drift,local_remote_max_abs=pairdrift,
                    local_response_l2=float(np.linalg.norm(clean[idx]-altered[1][idx])),**probe))
            # Joint permutation is an identity check, not the shuffled-value arm.
            permuted=context.jointly_permuted(seed=p['joint_permutation_seed'])
            other,_=forward(t,'normal_context',permuted,f'joint_permutation|{cls}|{seed}')
            rec=next(r for r in records if r['image']==row['image'] and r['seed']==seed)
            with np.load(run/rec['feature_files']['normal_context']) as z: expected=z['raw']
            error=float(np.max(np.abs(other-expected)))
            assert error<=p['raw_feature_tolerance'],('JOINT_PERMUTATION',error)
            checks.append(dict(kind='joint_permutation',class_name=cls,seed=seed,max_abs=error))
            del context,permuted,gpu_banks
            torch.cuda.empty_cache()

    assert state_before == {k:tensor_sha(v) for k,v in wrapper.model.state_dict().items()}, 'MODEL_CHANGED'
    save(run/'feature_manifest.json',features)
    save(run/'predictions/manifest.json',records)
    save(run/'parity.json',checks)
    save(run/'costs.json',costs)
    save(run/'execution.json',dict(status='COMPLETE_PREDICTIONS',forwards=count,training_updates=0,gt_masks_decoded=0,
        elapsed_seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),gpu_name=torch.cuda.get_device_name(0),
        shared=True,runtime=runtime,model_state_unchanged=True,inherited_baseline_records=504,standalone_efficiency='NOT_MEASURED_IN_PRODUCER'))
    event('PREDICTIONS_COMPLETE',forwards=count)
    save(run/'prediction_seal.json',dict(protocol_sha256=sha(protocol_path),cohort_sha256=sha(run/'cohort.json'),
        manifest_sha256=sha(run/'predictions/manifest.json'),feature_manifest_sha256=sha(run/'feature_manifest.json'),
        bank_manifest_sha256=sha(run/'bank_manifest.json'),context_seal_sha256=sha(run/'context_seal.json'),
        context_manifest_sha256=sha(run/'context_manifest.json'),parent_hashes=p['parent_hashes'],
        events_sha256=sha(run/'events.jsonl'),
        prediction_forward_ledger_sha256=sha(run/'forward_ledger.jsonl'),
        parity_sha256=sha(run/'parity.json'),execution_sha256=sha(run/'execution.json'),gt_masks_decoded=0))
    print(json.dumps(dict(status='SEALED',forwards=count,records=len(records))),flush=True)


def benchmark(protocol_path, run):
    """Same-process, same-device end-to-end benchmark, including mask encoder."""
    p=read(protocol_path)
    verify_failed_attempt(p)
    seal=read(run/'prediction_seal.json')
    assert p['status']=='FROZEN' and p['arms']==ARMS
    assert seal['protocol_sha256']==sha(protocol_path)
    assert seal['parent_hashes']==p['parent_hashes']
    for name in ('cohort','bank_manifest','context_manifest','execution'):
        assert sha(run/(name+'.json'))==seal[name+'_sha256'],name
    assert sha(run/'predictions/manifest.json')==seal['manifest_sha256']
    for name,expected in p['parent_hashes'].items():
        assert sha(Path(p['source_run'])/name)==expected,name
    for name,expected in p['asset_sha256'].items():
        assert sha(Path(p['asset_root'])/name)==expected,name
    for name,expected in p['code_sha256'].items():
        assert sha(Path(__file__).parent/name)==expected
    assert read(run/'execution.json')['status']=='COMPLETE_PREDICTIONS'
    import cv2
    import faiss
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from scipy.ndimage import gaussian_filter
    from normal_context_encoder import FixedNormalContextEncoder,ContextCache
    sys.path.insert(0,str(Path(p['asset_root'])/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model
    torch.set_num_threads(2); faiss.omp_set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
        standard_sdpa_flags=dict(flash=torch.backends.cuda.flash_sdp_enabled(),
            memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
            math=torch.backends.cuda.math_sdp_enabled(),
            cudnn=getattr(torch.backends.cuda,'cudnn_sdp_enabled',lambda:None)()),
        conditioned_sdpa='MATH_ONLY', standard_kernel='automatic dispatch; exact selected kernel not profiled')
    wrapper=load_frozen_model('cuda:0',dict(smaller_edge=448))
    wrapper.model.eval().requires_grad_(False)
    encoder=FixedNormalContextEncoder(wrapper.model,shuffle_seed=p['shuffle_seed'])
    cohort=read(run/'cohort.json'); source=Path(p['source_run']); root=Path(p['data_root'])
    saved={(r['image'],r['seed']):r for r in read(run/'predictions/manifest.json')}
    old_banks=read(source/'bank_manifest.json'); new_banks=read(run/'bank_manifest.json')
    context_rows=read(run/'context_manifest.json')
    count=len((run/'forward_ledger.jsonl').read_text().splitlines())
    initial_count=count; start=time.monotonic(); results=[]; bank_costs=[]
    for cls in p['classes']:
        rows=[]
        for label in (0,1):
            rows.extend(sorted((r for r in cohort['samples'] if r['class_name']==cls and r['role']=='query' and r['label']==label),
                               key=lambda r:r['image'])[:2])
        for row in rows:
            assert sha(root/row['image'])==row['sha256']
            rec=saved[row['image'],0]
            assert sha(run/'predictions'/rec['file'])==rec['sha256']
        for arm in ARMS:
            context=None
            bankrow=next(r for r in (old_banks if arm in ARMS[:2] else new_banks) if r['class_name']==cls and r['seed']==0)
            bankroot=source if arm in ARMS[:2] else run
            assert sha(bankroot/bankrow['file'])==bankrow['sha256']
            keys=['deep'] if arm=='official' else ['deep','mid'] if arm=='independent_mean' else [arm]
            with np.load(bankroot/bankrow['file']) as z:
                bank={key:torch.from_numpy(z[key]).cuda() for key in keys}
            if arm in ('normal_context','shuffled_value'):
                cr=next(r for r in context_rows if r['class_name']==cls and r['seed']==0)
                assert sha(run/cr['file'])==cr['sha256']
                context=ContextCache.from_state(torch.load(run/cr['file'],weights_only=True,map_location='cpu'),device='cuda:0')
            persistent=int(torch.cuda.memory_allocated())
            bank_costs.append(dict(class_name=cls,arm=arm,bank_bytes=sum(x.numel()*x.element_size() for x in bank.values()),
                context_bytes=0 if context is None else sum(x.numel()*x.element_size() for x in (*context.keys,*context.values)),
                persistent_gpu_bytes=persistent))
            # One excluded warmup per method/class; three measured repetitions on each fixed image.
            sequence=[(rows[0],-1)]+[(row,repeat) for repeat in range(3) for row in rows]
            for row,repeat in sequence:
                n=1 if arm in ARMS[:2] else 2
                assert count+n<=p['forward_cap']
                assert time.monotonic()-start<p['benchmark_seconds']
                for _ in range(n):
                    count+=1
                    with (run/'forward_ledger.jsonl').open('a') as f:
                        f.write(json.dumps(dict(number=count,reason=f"benchmark|{cls}|{arm}|{row['image']}|{repeat}"))+'\n')
                        f.flush();os.fsync(f.fileno())
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();ts=time.monotonic()
                rgb=cv2.cvtColor(cv2.imread(str(root/row['image'])),cv2.COLOR_BGR2RGB)
                t,grid=wrapper.prepare_image(rgb);t=t.unsqueeze(0).cuda()
                with torch.inference_mode():
                    standard=wrapper.model.get_intermediate_layers(t,n=[5,11] if arm=='independent_mean' else [11],norm=True)
                    deep=standard[-1][0].cpu().numpy()
                    np.random.seed(0)
                    keep=np.asarray(wrapper.compute_background_mask(deep,grid,threshold=10,masking_type=True),bool)
                    if arm in ARMS[:2]:
                        raw=[deep] if arm=='official' else [deep,standard[0][0].cpu().numpy()]
                    else:
                        with sdpa_kernel(SDPBackend.MATH):
                            raw=[encoder.encode(t,mode=arm,context=context)[0].cpu().numpy()]
                    dist=[]
                    for key,a in zip(keys,raw):
                        a=a.copy();faiss.normalize_L2(a)
                        dist.append(match(a[keep],bank[key],torch))
                    grid_values=np.zeros(int(np.prod(grid)),dtype=np.float64)
                    grid_values[keep]=sum(dist)/len(dist)
                    score=top1(grid_values)
                    native=gaussian_filter(cv2.resize(grid_values.reshape(grid),(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR),sigma=4)
                torch.cuda.synchronize();elapsed=time.monotonic()-ts
                peak=int(torch.cuda.max_memory_allocated())
                assert peak<p['gpu_bytes']
                rec=saved[row['image'],0]
                with np.load(run/'predictions'/rec['file']) as z:
                    score_error=abs(score-float(z['image_scores'][ARMS.index(arm)]))
                    grid_error=float(np.max(np.abs(grid_values-z['grid_scores'][ARMS.index(arm)].ravel())))
                    assert np.array_equal(keep,z['keep'])
                assert max(score_error,grid_error)<=p['distance_tolerance'],('BENCHMARK_PARITY',arm,score_error,grid_error)
                assert np.isfinite(native).all()
                results.append(dict(class_name=cls,arm=arm,image=row['image'],label=row['label'],repeat=repeat,
                    warmup=repeat<0,seconds=elapsed,peak_gpu_bytes=peak,score_error=score_error,grid_error=grid_error))
            del bank,context,standard,raw,t
            torch.cuda.empty_cache()
            print(json.dumps(dict(stage='benchmark',class_name=cls,arm=arm,forwards=count)),flush=True)
    save(run/'efficiency.json',dict(status='COMPLETE',shared=True,runtime=runtime,device=torch.cuda.get_device_name(0),seed=0,
        includes=['RGB_decode','official_preprocess','feature_extraction','official_mask_encoder_for_new_arms','PCA_mask',
            'exhaustive_GPU_matching','image_score','native_bilinear_sigma4_map'],
        excludes=['one_time_context_and_bank_construction','input_file_hashing','parity_checks','warmup'],
        backend_note='All five arms use identical exhaustive CUDA matching; baseline scores checked against official FAISS cache.',
        records=results,storage=bank_costs,forwards=count-initial_count,total_forward_reservations=count,
        elapsed_seconds=time.monotonic()-start,protocol_sha256=sha(protocol_path)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['prepare','infer','benchmark'])
    ap.add_argument('--protocol',type=Path,required=True)
    ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args()
    try:
        {'prepare':prepare,'infer':infer,'benchmark':benchmark}[args.stage](args.protocol,args.run)
    except Exception as exc:
        if not (args.run/'failure.json').exists():
            save(args.run/'failure.json',dict(status='FAILED',stage=args.stage,error=repr(exc),traceback=traceback.format_exc(),
                policy='Preserve partial outputs and original failure; no automatic encoder restart'))
        raise


if __name__=='__main__': main()
