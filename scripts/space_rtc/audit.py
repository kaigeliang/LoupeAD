#!/usr/bin/env python3
"""Independent CPU-only audit of frozen SPACE-RTC attempt01.

Never imports producer modules, executes models, or changes sealed results.
Only run against the real attempt after A reports COMPLETE. Uses NumPy
order statistics/interpolation/counts and PIL GT decode; shares only OpenCV's
nearest affine rasterizer for the declared rotated-GT convention.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import argparse
from collections import defaultdict, Counter
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
import numpy as np

ARMS = ['space', 'same_aug', 'aug_kd', 'rtc']
CLASSES = ['capsules', 'cashew']
CONDS = ['clean', 'dim', 'bright', 'rot_p12', 'rot_m12', 'blur', 'combined']
CONTRACT_SHA = '9051c021f47e7c9e9f6808d8f46bb46328158b5338f7bc52a949042d38530c8c'
PROTOCOL_SHA = '8edde9871415cc9dabacf5c7474acdcfd04452988330028a47c577fa4bdd3c0e'
COHORT_SHA = '3ad6883fafed5e5cd44b7c68dd4eda85019f275e489dbf35e6ea6fdd40238927'
TEACHER_SHA = 'a66e1513cbc252e7907531ef4536155e338a48e8edf3a5e6a66498f661414b9c'
COMMON_SHA = '0c40d52b7999cfca890ad42dc8171ed538f37c7e1d0f4b669db834ee5232fee8'
# Independent FP64 calculation versus saved FP32 maps, fixed before results.
MAP_ATOL, MAP_RTOL = 2e-6, 2e-5


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    Path(p).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def child(root, rel):
    root = Path(root).resolve()
    p = (root / rel).resolve()
    if not p.is_relative_to(root):
        raise AssertionError('path leaves intended root: '+str(rel))
    return p


class Audit:
    def __init__(self, seconds=1200):
        self.start = time.monotonic()
        self.seconds = seconds
        self.checks = 0
        self.numeric_values = 0
        self.max_errors = defaultdict(float)
        self.inputs = {}

    def guard(self):
        if time.monotonic()-self.start > self.seconds:
            raise TimeoutError('independent CPU audit budget exceeded')

    def require(self, condition, message):
        self.guard()
        self.checks += 1
        if not bool(condition):
            raise AssertionError(message)

    def equal(self, got, expected, message):
        self.require(got == expected, message+f': {got!r} != {expected!r}')

    def near(self, got, expected, name, atol=1e-12, rtol=1e-12):
        a = np.asarray(got, dtype=np.float64)
        b = np.asarray(expected, dtype=np.float64)
        self.require(a.shape == b.shape, name+' shape')
        self.require(np.isfinite(a).all() and np.isfinite(b).all(), name+' finite')
        error = np.abs(a-b)
        m = float(error.max()) if error.size else 0.
        self.max_errors[name] = max(self.max_errors[name], m)
        self.numeric_values += int(error.size)
        self.require(np.all(error <= atol+rtol*np.abs(b)), name+f' max_abs_error={m:.12g}')

    def bind(self, p, expected=None):
        p = Path(p).resolve()
        h = sha(p)
        if expected is not None:
            self.equal(h, expected, 'file SHA '+str(p))
        if str(p) in self.inputs:
            self.equal(h, self.inputs[str(p)], 'already-read file unchanged '+str(p))
        self.inputs[str(p)] = h
        return h

    def rehash(self):
        for p, h in list(self.inputs.items()):
            self.equal(sha(p), h, 'end rehash '+p)


def linear_quantile(values, q):
    x = np.sort(np.asarray(values, dtype=np.float64).ravel())
    if not len(x):
        raise ValueError('empty quantile')
    r = (len(x)-1)*float(q)
    lo, hi = int(np.floor(r)), int(np.ceil(r))
    return float(x[lo] + (x[hi]-x[lo])*(r-lo))


def torch_rank_quantile(values, q):
    """FP64 interpolation at PyTorch's FP32 quantile rank; no torch sort."""
    x = np.sort(np.asarray(values, dtype=np.float32).ravel())
    rank = float(np.float32(np.float32(len(x)-1)*np.float32(q)))
    lo, hi = int(np.floor(rank)), int(np.ceil(rank))
    return float(x[lo])+(float(x[hi])-float(x[lo]))*(rank-lo)


def restore_maps(raw, quantiles):
    """FP64 normalization, 4-pixel zero padding, independent bilinear 64→256."""
    a = np.asarray(raw, dtype=np.float64)
    q = np.asarray(quantiles, dtype=np.float64)
    if a.shape != (2,56,56) or q.shape != (2,2):
        raise ValueError('raw map/quantile dimensions')
    if not np.isfinite(a).all() or not np.isfinite(q).all() or np.any(q[:,1] <= q[:,0]):
        raise ValueError('nonfinite/degenerate map normalization')
    a = .1*(a-q[:,0,None,None])/(q[:,1]-q[:,0])[:,None,None]
    a = np.pad(a, ((0,0),(4,4),(4,4)))
    coord = (np.arange(256, dtype=np.float64)+.5)/4-.5
    lo = np.floor(coord).astype(int)
    w = coord-lo
    hi = np.clip(lo+1, 0,63);lo = np.clip(lo,0,63)
    horizontal = a[:,:,lo]*(1-w)[None,None,:] + a[:,:,hi]*w[None,None,:]
    return horizontal[:,lo,:]*(1-w)[None,:,None] + horizontal[:,hi,:]*w[None,:,None]


def scores_from_saved(maps):
    """Independent two-channel mean with a single float32 rounding, then max."""
    a = np.asarray(maps)
    if a.shape != (2,256,256) or a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError('saved map shape/dtype/finite')
    total = ((a[0].astype(np.float64)+a[1].astype(np.float64))/2).astype(np.float32)
    return float(total.max()), float(a[0].max()), total


def binary_counts(rows, key='alert'):
    labels = np.asarray([r['label'] for r in rows], dtype=np.int64)
    alerts = np.asarray([r[key] for r in rows], dtype=bool)
    n, a = int((labels==0).sum()), int((labels==1).sum())
    fp, fn = int(((labels==0)&alerts).sum()), int(((labels==1)&~alerts).sum())
    return dict(normal_n=n, anomaly_n=a, FP=fp, FN=fn,
                FPR=fp/n if n else None, FNR=fn/a if a else None)


def metrics_and_gates(rows):
    metrics = {}
    for arm in ARMS:
        metrics[arm] = {}
        for cls in ['pooled']+CLASSES:
            metrics[arm][cls] = {}
            for condition in CONDS+['perturbed']:
                rr = [r for r in rows if r['arm']==arm and (cls=='pooled' or r['class_name']==cls)
                      and (r['condition']!='clean' if condition=='perturbed' else r['condition']==condition)]
                metrics[arm][cls][condition] = {'total':binary_counts(rr), 'structural':binary_counts(rr,'structural_alert')}
    gates = []
    for control in ARMS[:-1]:
        for cls in ['pooled']+CLASSES:
            for condition in CONDS+['perturbed']:
                for measure in ['FP','FN']:
                    a = metrics['rtc'][cls][condition]['total'][measure]
                    b = metrics[control][cls][condition]['total'][measure]
                    strict = cls=='pooled' and condition=='perturbed' and measure=='FP'
                    gates.append(dict(control=control,class_name=cls,condition=condition,measure=measure,
                                      rtc=a,control_value=b,strict=strict,**{'pass':a<b if strict else a<=b}))
    by = defaultdict(list)
    for r in rows:
        by[r['arm'],r['id']].append(r)
    worst = {}
    for arm in ARMS:
        rr = [v for (a,_),v in by.items() if a==arm]
        worst[arm] = dict(normal_any_FP=sum(any(x['alert'] for x in v) for v in rr if v[0]['label']==0),
                          anomaly_any_FN=sum(any(not x['alert'] for x in v) for v in rr if v[0]['label']==1))
    return metrics,gates,worst


def paired_bootstrap(rows, control):
    index = {(r['arm'],r['id'],r['condition']):r for r in rows}
    # Preserve frozen encounter order for exact reproduction of sampled source IDs.
    sources = {}
    for r in rows:
        sources.setdefault(r['id'],(r['class_name'],r['label']))
    rng = np.random.default_rng(11204)
    answer = {}
    for label,key in [(0,'FPR'),(1,'FNR')]:
        group_values = []
        for cls in CLASSES:
            ids = [sid for sid,(c,y) in sources.items() if c==cls and y==label]
            errors = np.empty((len(ids),6),dtype=np.int64)
            for i,sid in enumerate(ids):
                for j,condition in enumerate(CONDS[1:]):
                    candidate = bool(index['rtc',sid,condition]['alert'])
                    reference = bool(index[control,sid,condition]['alert'])
                    errors[i,j] = (int(not candidate)-int(not reference)) if label else (int(candidate)-int(reference))
            group_values.append(errors.sum(1))
        # Each of the two strata has exactly 32 sources: 384 observations but 64 independent clusters.
        draws = []
        for v in group_values:
            ids = rng.integers(0,len(v),(2000,len(v)))
            draws.append(v[ids].sum(1))
        sampled = (draws[0]+draws[1])/(6*sum(len(v) for v in group_values))
        point = sum(v.sum() for v in group_values)/(6*sum(len(v) for v in group_values))
        answer[key] = {'delta':float(point),'source_paired_95ci':[linear_quantile(sampled,.025),linear_quantile(sampled,.975)]}
    return answer


def exact_support_downsample(mask, target=256):
    """Any positive native-pixel/cell area intersection, using integer summed area."""
    x = np.asarray(mask,dtype=np.int64)
    h,w = x.shape
    integral = np.pad(x.cumsum(0).cumsum(1),((1,0),(1,0)))
    yl = np.arange(target)*h//target
    yh = ((np.arange(target)+1)*h+target-1)//target
    xl = np.arange(target)*w//target
    xh = ((np.arange(target)+1)*w+target-1)//target
    sums = integral[yh[:,None],xh[None,:]]-integral[yl[:,None],xh[None,:]]-integral[yh[:,None],xl[None,:]]+integral[yl[:,None],xl[None,:]]
    return sums>0


def transformed_gt(mask, condition):
    import cv2
    cv2.setNumThreads(2)
    gt = exact_support_downsample(mask).astype(np.uint8)
    # Cross-check the producer's AREA-positive convention without using it to derive support.
    replay = cv2.resize(np.asarray(mask,dtype=np.float32),(256,256),interpolation=cv2.INTER_AREA)>0
    if not np.array_equal(gt.astype(bool),replay):
        raise AssertionError('integer native-overlap support differs from declared AREA-positive GT grid')
    valid = np.ones((256,256),dtype=np.uint8)
    if condition in ('rot_p12','rot_m12','combined'):
        degree = -12 if condition=='rot_m12' else 12
        rad = degree*np.pi/180
        c,s = np.cos(rad),np.sin(rad)
        # Explicit forward matrix, rather than producer getRotationMatrix2D call.
        matrix = np.array([[c,s,(1-c)*127.5-s*127.5],[-s,c,s*127.5+(1-c)*127.5]])
        gt = cv2.warpAffine(gt,matrix,(256,256),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpAffine(valid,matrix,(256,256),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    return gt.astype(bool),valid.astype(bool)


def verify_inputs(root, audit):
    audit.bind(root/'contract.json',CONTRACT_SHA)
    contract = read_json(root/'contract.json')
    expected_keys = {'manifest.json','protocol.json'}|{'source/'+x+'.py' for x in ['model','run','check','launch','evaluate']}
    audit.equal(set(contract['files']),expected_keys,'exact frozen contract file set')
    for rel,h in contract['files'].items():
        audit.bind(child(root,rel),h)
    audit.bind(root/'protocol.json',PROTOCOL_SHA)
    protocol = read_json(root/'protocol.json')
    for k,v in [('status','FROZEN_BEFORE_TRAINING'),('steps_per_arm',10000),('warmup',5000),('arms',ARMS),('classes',CLASSES)]:
        audit.equal(protocol[k],v,'frozen protocol '+k)
    m = read_json(root/'manifest.json')
    audit.equal(m['cohort_sha256'],COHORT_SHA,'historical cohort identity')
    audit.equal(m['teacher_sha256'],TEACHER_SHA,'teacher identity in manifest')
    audit.equal(m['common_sha256'],COMMON_SHA,'asset source identity in manifest')
    audit.equal(m['gt_decodes'],0,'prepared GT decode count')
    assets,data = Path(contract['assets']),Path(contract['data'])
    audit.bind(assets/'teacher_medium.pth',TEACHER_SHA)
    audit.bind(assets/'common.py',COMMON_SHA)
    samples = m['samples'];by = {r['id']:r for r in samples}
    audit.equal(len(samples),168,'all cohort source records')
    audit.equal(len(by),168,'source IDs unique')
    roles = {}
    for cls in CLASSES:
        train,norm = m['references'][cls],m['map_norm'][cls]
        cal = [r for r in samples if r['class_name']==cls and r['role']=='cal']
        query = [r for r in samples if r['class_name']==cls and r['role']=='query']
        audit.equal(len(train),4,'K4 '+cls);audit.equal(len(set(train)),4,'unique K4 '+cls)
        audit.equal(len(norm),8,'V8 '+cls);audit.equal(len(set(norm)),8,'unique V8 '+cls)
        audit.equal(len(cal),20,'cal20 '+cls);audit.require(all(r['label']==0 and r['mask'] is None for r in cal),'all cal normal')
        audit.equal(Counter(r['label'] for r in query),Counter({0:32,1:32}),'full normal/anomaly coverage '+cls)
        sets = [set(train),set(norm),{r['image'] for r in cal},{r['image'] for r in query}]
        audit.equal(len(set.union(*sets)),sum(len(s) for s in sets),'train/norm/cal/query disjoint '+cls)
        roles[cls] = {'train':train,'norm':norm,'cal':[r['id'] for r in cal],'query':[r['id'] for r in query]}
    used = set()
    for cls in CLASSES:
        used.update(roles[cls]['train']+roles[cls]['norm'])
    used.update(r['image'] for r in samples)
    audit.equal(len(used),192,'unique input RGB files')
    for rel in sorted(used):
        audit.bind(child(data,rel),m['identities'][rel]['sha256'])
    for r in samples:
        audit.equal(r['sha256'],m['identities'][r['image']]['sha256'],'sample/image hash agreement')
        if r['mask']:
            audit.bind(child(data,r['mask']),r['mask_sha256'])
    audit.bind(root/'prediction_seal.json')
    seal = read_json(root/'prediction_seal.json')
    audit.equal(seal['status'],'SEALED_PRE_GT','seal state');audit.equal(seal['gt_decodes'],0,'seal GT0')
    audit.equal(seal['manifest_sha256'],contract['files']['manifest.json'],'sealed manifest')
    audit.equal(seal['contract_sha256'],CONTRACT_SHA,'sealed contract')
    for rel,h in seal['files'].items():
        audit.bind(child(root,rel),h)
    rows = read_json(root/'predictions.json')
    audit.equal(len(rows),3584,'all model/query/condition records')
    idx = {(r['arm'],r['id'],r['condition']):r for r in rows}
    query_ids = {r['id'] for r in samples if r['role']=='query'}
    expected = {(a,i,c) for a in ARMS for i in query_ids for c in CONDS}
    audit.equal(set(idx),expected,'exact prediction identity Cartesian product')
    audit.equal(len(idx),len(rows),'unique prediction identities')
    mapfiles = set()
    for r in rows:
        sample = by[r['id']]
        audit.equal(r['class_name'],sample['class_name'],'prediction class identity')
        audit.equal(r['label'],sample['label'],'prediction label identity')
        key = hashlib.sha256((r['id']+'|'+r['condition']).encode()).hexdigest()[:20]
        expected_file = f"{r['class_name']}/{r['arm']}/predictions/{key}.npz"
        audit.equal(r['map_file'],expected_file,'prediction filename identity')
        mapfiles.add(expected_file)
    expected_files = mapfiles|{'predictions.json'}
    expected_files |= {f'{c}/{a}/predictions/{n}' for c in CLASSES for a in ARMS for n in ['calibration.json','calibration_inputs.npz']}
    audit.equal(set(seal['files']),expected_files,'seal exact file set')
    for name in ['pipeline_status.json','execution.json','evaluation/summary.json','evaluation/changes.json']:
        audit.bind(root/name)
    pipeline,execution = read_json(root/'pipeline_status.json'),read_json(root/'execution.json')
    audit.equal(pipeline['status'],'COMPLETE','full pipeline complete before audit')
    audit.equal([r['name'] for r in pipeline['stages']],['capsules_warmup','cashew_warmup','capsules_arms','cashew_arms','predict','evaluate'],'exact stage order')
    audit.require(all(r['returncode']==0 for r in pipeline['stages']),'all producer stages exit zero')
    audit.equal(execution['contract_sha256'],CONTRACT_SHA,'execution bound to contract')
    audit.near(execution['deadline_unix']-execution['started_unix'],21600.,'formal budget seconds',0,0)
    audit.require(pipeline['elapsed_seconds']<=21601,'formal pipeline deadline respected')
    audit.equal(pipeline['started_unix'],execution['started_unix'],'same cumulative start')
    return contract,m,roles,rows,idx,pipeline


def tensor_hash(t):
    a = t.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()+b'|'+str(a.shape).encode()+b'|')
    h.update(a.tobytes(order='C'))
    return h.hexdigest()


def audit_training(root, contract, roles, audit):
    import torch
    torch.set_num_threads(2)
    teacher = torch.load(Path(contract['assets'])/'teacher_medium.pth',map_location='cpu',weights_only=True)
    teacher_hash = {k:tensor_hash(v) for k,v in teacher.items()}
    del teacher
    loop_counts = Counter();records = [];plans = {};checkpoints = {}
    for cls in CLASSES:
        warm_hashes = None;starts = []
        plan = [int(np.random.Generator(np.random.PCG64(123000+i)).integers(4)) for i in range(10000)]
        plans[cls] = {'kind':'DETERMINISTIC_PLAN_FROM_FROZEN_SOURCE_NOT_OBSERVED_STEP_LEDGER',
                      'source_ids':roles[cls]['train'],'indices_sha256':hashlib.sha256(np.asarray(plan,dtype=np.uint8).tobytes()).hexdigest(),
                      'warmup_counts':dict(Counter(str(x) for x in plan[:5000])),
                      'postwarmup_counts':dict(Counter(str(x) for x in plan[5000:])),
                      'first_16_indices':plan[:16],'first_16_postwarmup_indices':plan[5000:5016]}
        for segment in ['warmup']+ARMS:
            folder = root/cls/segment
            audit.bind(folder/'receipt.json');audit.bind(folder/'train.jsonl')
            receipt = read_json(folder/'receipt.json')
            h = audit.bind(folder/'final.pt',receipt['checkpoint_sha256'])
            checkpoints[cls,segment] = h
            state = torch.load(folder/'final.pt',map_location='cpu',weights_only=True)
            start,end = (0,5000) if segment=='warmup' else (5000,10000)
            arm = 'space' if segment=='warmup' else segment
            audit.equal(state['step'],end,'saved optimizer endpoint')
            for field,value in [('class_name',cls),('arm',arm),('start',start),('end',end),('seed',0)]:
                audit.equal(receipt[field],value,'segment receipt '+field)
                audit.equal(state['meta'][field],value,'checkpoint metadata '+field)
            audit.equal(receipt['reload_exact'],True,'producer checkpoint reload assertion')
            audit.require(0<receipt['peak_allocated_bytes']<=24*1024**3,'training memory budget')
            post = segment!='warmup';extra = post and arm!='space'
            expected_calls = {'teacher':5000*(1+int(extra)),'student':5000*(1+2*int(post)+int(extra)),
                              'student_ema':5000,'ae':5000,'fm':5000}
            audit.equal(receipt['forwards'],expected_calls,'loop network-call ledger')
            audit.equal(state['meta']['forwards'],expected_calls,'checkpoint loop-call ledger')
            loop_counts.update(expected_calls)
            logs = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
            audit.equal([x['step'] for x in logs],[i+1 for i in range(start,end) if i%100==0 or i==end-1],'exact sampled log steps')
            audit.require(all(np.isfinite(list(x.values())).all() for x in logs),'finite sampled training logs')
            audit.require(all(logs[i]['elapsed_s']<=logs[i+1]['elapsed_s'] for i in range(len(logs)-1)),'monotone segment log elapsed')
            for log in logs:
                for k in ['clean_gate','weak_gate','strong_gate','extra_gate']:
                    if k in log:audit.require(0<=log[k]<=1,'training mask density bounded')
                expected_loss = log['kd']+log['scl']+log['logical']+log.get('extra',0)
                audit.near(log['loss'],expected_loss,'logged loss arithmetic',2e-6,2e-5)
            model_state = state['model']
            for k,h0 in teacher_hash.items():
                audit.equal(tensor_hash(model_state['teacher.'+k]),h0,'fixed teacher checkpoint tensor '+k)
            normhash = {k:tensor_hash(model_state[k]) for k in ['teacher_mean','teacher_std']}
            if warm_hashes is None:warm_hashes = normhash
            else:audit.equal(normhash,warm_hashes,'K4 normalization unchanged across branch')
            audit.require(np.all(model_state['teacher_std'].numpy()>1e-8),'positive teacher scale')
            criterion = state['criterion']
            audit.equal(tuple(criterion.shape),(1,384,56,56),'criterion elementwise dimension')
            audit.require(bool(torch.isfinite(criterion).all() and (criterion>=0).all()),'criterion finite nonnegative')
            for key,value in model_state.items():
                audit.require(bool(torch.isfinite(value).all()),'finite saved parameter '+key)
            opt = state['optimizer'];groups = opt['param_groups']
            audit.equal(len(groups),2,'two Adam parameter groups')
            parameters = []
            for group,decay in zip(groups,[1e-5,1e-6]):
                parameters += list(group['params'])
                audit.equal(group['lr'],1e-4,'fixed learning rate')
                audit.equal(group['weight_decay'],decay,'Adam weight decay')
                audit.equal(tuple(group['betas']),(.9,.999),'Adam betas')
                audit.equal(group['eps'],1e-8,'Adam epsilon')
            audit.equal(set(parameters),set(opt['state']),'all optimizer parameters have state')
            for param,entry in opt['state'].items():
                audit.equal(int(entry['step'].item()),end,'actual per-parameter optimizer step')
                audit.require(bool(torch.isfinite(entry['exp_avg']).all() and torch.isfinite(entry['exp_avg_sq']).all()),'finite optimizer moments')
                audit.require(bool((entry['exp_avg_sq']>=0).all()),'nonnegative second moment')
            if post:
                starts.append({k:logs[0][k] for k in ['kd','scl','logical','clean_gate','weak_gate','strong_gate']})
            records.append({'class_name':cls,'segment':segment,'checkpoint_sha256':h,'optimizer_step':end,
                            'logged_first_step':logs[0],'logged_last_step':logs[-1],'forwards_in_training_loop':expected_calls})
            del state,model_state,opt,criterion
            gc.collect();audit.guard()
        for start in starts[1:]:
            audit.equal(start,starts[0],'identical first post-fork core losses/gates across all four arms')
    # Auxiliary calls derive from the frozen serial launch/control flow, not an independent forward log.
    auxiliary = {'clean_teacher_cache':16,'checkpoint_reload_maps':20,'prediction_maps':3584,
                 'threshold_calibration_maps':160,'map_normalization_maps':64}
    totals = dict(loop_counts)
    totals['teacher'] += 16+20+3584+160+64
    for key in ['student_ema','ae','fm']:totals[key] += 20+3584+160+64
    return {'segments':records,'plans':plans,'training_loop_network_calls':dict(loop_counts),
            'source_derived_auxiliary_calls':auxiliary,'source_derived_formal_total_network_calls':totals,
            'actual_optimizer_steps':50000,'independent_arm_equivalent_steps':80000,
            'fork_evidence':'Frozen-source warmup reload + identical first post-fork core losses + checkpoint/optimizer endpoints; no per-arm initial-state digest or per-step data ledger was saved.',
            'not_claimed':'Independent historical replay of every step/input or proof of all intermediate training states. Smoke is outside this formal attempt and must be accounted separately.'},checkpoints


def audit_calibration(root, roles, audit):
    answer = {}
    for cls in CLASSES:
        for arm in ARMS:
            folder = root/cls/arm/'predictions'
            c = read_json(folder/'calibration.json')
            with np.load(folder/'calibration_inputs.npz',allow_pickle=False) as a:
                audit.equal(set(a.files),{'cal_ids','norm_ids','cal_raw','norm_raw'},'calibration cache exact keys')
                audit.equal(a['cal_ids'].tolist(),roles[cls]['cal'],'ordered cal IDs')
                audit.equal(a['norm_ids'].tolist(),roles[cls]['norm'],'ordered normalization IDs')
                cal,norm = a['cal_raw'],a['norm_raw']
                audit.equal(cal.shape,(20,2,56,56),'cal map shape');audit.equal(norm.shape,(8,2,56,56),'normalization map shape')
                audit.require(cal.dtype==np.float32 and norm.dtype==np.float32,'raw calibration float32')
                audit.require(np.isfinite(cal).all() and np.isfinite(norm).all() and (cal>=0).all() and (norm>=0).all(),'nonnegative finite raw map scores')
                q = [[torch_rank_quantile(norm[:,j],p) for p in [.90,.995]] for j in range(2)]
                audit.near(c['quantiles'],q,'normalization quantile independent rank',2e-6,2e-5)
                # Reconstruct using frozen saved quantiles: isolates map arithmetic from quantile rounding.
                replay = [restore_maps(x,c['quantiles']) for x in cal]
                total = [float(((x[0]+x[1])/2).max()) for x in replay]
                structural = [float(x[0].max()) for x in replay]
            saved = [c['cal_scores'][i] for i in roles[cls]['cal']]
            audit.equal(set(c['cal_scores']),set(roles[cls]['cal']),'all cal scores')
            audit.near(saved,total,'all calibration total scores',MAP_ATOL,MAP_RTOL)
            audit.near(c['threshold'],linear_quantile(saved,.95),'exact total threshold from saved cal scores',1e-12,1e-12)
            audit.near(c['structural_threshold'],linear_quantile(structural,.95),'structural threshold from raw cal maps',MAP_ATOL,MAP_RTOL)
            audit.equal(c['gt_decodes'],0,'calibration GT0')
            answer[cls,arm] = c
    return answer


def audit_predictions(root,rows,calibrations,checkpoints,audit):
    diagnostic = {'numerically_close_to_total_threshold':[], 'query_maps':0}
    for r in rows:
        cls,arm = r['class_name'],r['arm'];c=calibrations[cls,arm]
        audit.equal(r['checkpoint_sha256'],checkpoints[cls,arm],'prediction model checkpoint')
        audit.equal(r['threshold'],c['threshold'],'frozen clean-only total threshold')
        with np.load(child(root,r['map_file']),allow_pickle=False) as a:
            audit.equal(set(a.files),{'raw','maps'},'query NPZ exact keys')
            raw,maps = a['raw'],a['maps']
            audit.equal(raw.shape,(2,56,56),'raw query shape')
            audit.require(raw.dtype==np.float32 and np.isfinite(raw).all() and (raw>=0).all(),'raw query finite nonnegative float32')
            reconstructed = restore_maps(raw,c['quantiles'])
            audit.near(maps,reconstructed,'all normalized query map cells',MAP_ATOL,MAP_RTOL)
            score,st,_ = scores_from_saved(maps)
        audit.equal(r['score'],score,'all image total scores exact from saved maps')
        audit.equal(r['structural_score'],st,'all image structural scores exact from saved maps')
        audit.equal(r['alert'],score>c['threshold'],'strict total alarm')
        audit.equal(r['structural_alert'],st>c['structural_threshold'],'strict structural alarm')
        if abs(score-c['threshold'])<=MAP_ATOL+MAP_RTOL*abs(c['threshold']):
            diagnostic['numerically_close_to_total_threshold'].append([arm,r['id'],r['condition'],score-c['threshold']])
        if r['condition']=='clean':
            audit.near(r['clean_residual_mse'],float(raw[0].mean(dtype=np.float64)),'clean scalar residual versus saved map',2e-6,2e-5)
        if r['condition'] in ['dim','bright','blur']:
            t,s,d,dot = [float(r[k]) for k in ['teacher_delta_mse','student_delta_mse','residual_delta_mse','delta_dot']]
            audit.require(np.isfinite([t,s,d,dot]).all() and min(t,s,d)>=0,'drift diagnostics finite and energies nonnegative')
            audit.near(d,t+s-2*dot,'residual drift identity',1e-6,1e-4)
            audit.require(dot*dot <= t*s+1e-6+1e-4*t*s,'drift Cauchy bound')
        diagnostic['query_maps'] += 1
    # Teacher/normalization is identical across arms. Only student changes.
    group=defaultdict(list)
    for r in rows:
        if 'teacher_delta_mse' in r:group[r['id'],r['condition']].append(r['teacher_delta_mse'])
    for values in group.values():
        audit.near(values,[values[0]]*4,'same teacher response across arms',1e-7,1e-6)
    diagnostic['drift_limitation']='Only saved scalar moments and raw residual maps are audited; teacher/student feature tensors were not saved, so no independent feature-difference recomputation is claimed.'
    return diagnostic


def compare_tree(actual,expected,audit,prefix):
    if isinstance(expected,dict):
        audit.equal(set(actual),set(expected),prefix+' exact keys')
        for k in expected:compare_tree(actual[k],expected[k],audit,prefix+'/'+str(k))
    elif isinstance(expected,list):
        audit.equal(len(actual),len(expected),prefix+' list length')
        for i,(x,y) in enumerate(zip(actual,expected)):compare_tree(x,y,audit,prefix+'/'+str(i))
    elif isinstance(expected,(float,np.floating)):
        audit.near(actual,expected,prefix,1e-12,1e-12)
    else:audit.equal(actual,expected,prefix)


def audit_metrics(root,rows,idx,m,audit):
    summary=read_json(root/'evaluation'/'summary.json')
    metrics,gates,worst=metrics_and_gates(rows)
    audit.equal(len(gates),144,'exact gate number')
    compare_tree(summary['metrics'],metrics,audit,'metrics')
    compare_tree(summary['gates'],gates,audit,'gates')
    compare_tree(summary['failed_gates'],[g for g in gates if not g['pass']],audit,'failed gates')
    compare_tree(summary['worst_source'],worst,audit,'worst source')
    boots={c:paired_bootstrap(rows,c) for c in ARMS[:-1]}
    compare_tree(summary['bootstrap'],boots,audit,'paired bootstrap')
    decision='PILOT_GO' if all(g['pass'] for g in gates) else 'NO_GO_FIXED_RECIPE'
    audit.equal(summary['scientific_decision'],decision,'scientific decision')
    audit.equal(summary['status'],'COMPLETE','evaluation completed')
    audit.equal(summary['prediction_seal_sha256'],sha(root/'prediction_seal.json'),'evaluation sealed prediction identity')
    mechanism={}
    for arm in ARMS:
        mechanism[arm]={}
        for label in [0,1]:
            for condition in ['dim','bright','blur']:
                rr=[r for r in rows if r['arm']==arm and r['label']==label and r['condition']==condition]
                mechanism[arm][str(label)+'/'+condition]={k:float(np.mean([r[k] for r in rr])) for k in ['teacher_delta_mse','student_delta_mse','residual_delta_mse','delta_dot']}
    compare_tree(summary['mechanism'],mechanism,audit,'saved scalar mechanism aggregation')
    return summary,{'decision':decision,'metrics':metrics,'gates':gates,'worst_source':worst,'bootstrap':boots}


def audit_changes(root,contract,m,rows,idx,summary,audit):
    from PIL import Image
    samples={s['id']:s for s in m['samples']}
    saved=read_json(root/'evaluation'/'changes.json')
    actual={(x['control'],x['id'],x['condition']):x for x in saved}
    audit.equal(len(actual),len(saved),'changed-case records unique')
    expected={}
    for control in ARMS[:-1]:
        for r in rows:
            if r['arm']!='rtc':continue
            other=idx[control,r['id'],r['condition']]
            if r['alert']!=other['alert']:expected[control,r['id'],r['condition']]=(r,other)
    audit.equal(set(actual),set(expected),'complete changed decisions including normal images')
    native_cache={};gt_cache={};counts=Counter();support=Counter();details=[]
    for key,(r,other) in expected.items():
        control,sid,condition=key
        kind=('rescue' if r['alert'] else 'new_FN') if r['label'] else ('new_FP' if r['alert'] else 'removed_FP')
        want={'control':control,'kind':kind,'id':sid,'class_name':r['class_name'],'condition':condition,
              'rtc_score':r['score'],'rtc_threshold':r['threshold'],'control_score':other['score'],
              'control_threshold':other['threshold'],'rtc_map':r['map_file'],'control_map':other['map_file']}
        counts[control+'/'+kind]+=1
        if r['label']:
            if sid not in native_cache:
                sample=samples[sid]
                # All mask bytes were bound in verify_inputs, before reaching this first decode.
                with Image.open(child(Path(contract['data']),sample['mask'])) as im:
                    native=np.asarray(im.convert('L'))>0
                audit.equal(list(native.shape),sample['native_hw'],'native GT geometry')
                audit.require(native.any(),'native anomalous GT nonempty')
                native_cache[sid]=native
            if (sid,condition) not in gt_cache:
                gt_cache[sid,condition]=transformed_gt(native_cache[sid],condition)
            gt,valid=gt_cache[sid,condition]
            want['GT_pixels_after_transform']=int(gt.sum())
            for label,record in [('rtc',r),('control',other)]:
                with np.load(root/record['map_file'],allow_pickle=False) as z:
                    _,_,total=scores_from_saved(z['maps'])
                peak=int(total.argmax());y,x=divmod(peak,256)
                want[label+'_GT_peak']=float(total[gt].max()) if gt.any() else None
                want[label+'_GT_above_threshold']=bool((total[gt]>record['threshold']).any())
                want[label+'_peak_in_GT']=bool(gt[y,x]);want[label+'_peak_in_valid']=bool(valid[y,x])
            if kind=='rescue':
                want['support']=('GT_TRANSFORM_EMPTY_UNASSESSABLE' if not gt.any() else
                                 'GT_SUPPORTED' if want['rtc_GT_above_threshold'] else 'NO_GT_SUPPORT')
                want['background_status']='NOT_DETERMINED_BY_GT_COMPLEMENT'
                support[control+'/'+want['support']]+=1
        compare_tree(actual[key],want,audit,'changed support '+str(key))
        details.append(want)
    audit.equal(summary['gt_decode_pairs'],len(gt_cache),'producer GT source/condition pair count')
    return {'counts':dict(counts),'rescues_by_support':dict(support),'all_changes':details,
            'independent_native_mask_decodes':len(native_cache),'gt_source_condition_pairs':len(gt_cache),
            'geometry':'Integer native positive-overlap grid; explicit affine matrix with shared OpenCV nearest rasterization. No semantic background label inferred from GT complement.'}


def selftest():
    import cv2
    import torch
    torch.set_num_threads(2);cv2.setNumThreads(2)
    audit=Audit(180)
    rng=np.random.default_rng(4211)
    for n in [1,2,20,3136,25088]:
        a=rng.normal(size=n).astype(np.float32)
        for q in [.025,.90,.95,.995]:
            audit.near(linear_quantile(a,q),np.quantile(a.astype(np.float64),q),'selftest linear quantile')
            value=float(torch.quantile(torch.from_numpy(a),torch.tensor(q,dtype=torch.float32)))
            audit.near(torch_rank_quantile(a,q),value,'selftest torch-rank quantile',2e-6,2e-6)
    for scale in [.001,1.,100.]:
        raw=np.abs(rng.normal(size=(2,56,56))).astype(np.float32)*scale
        q=np.array([[.1,.9],[.05,.8]],dtype=np.float32)*scale
        x=torch.from_numpy(raw[None]);qt=torch.from_numpy(q)
        normalized=.1*(x-qt[:,0][None,:,None,None])/(qt[:,1]-qt[:,0])[None,:,None,None]
        ref=torch.nn.functional.interpolate(torch.nn.functional.pad(normalized,(4,4,4,4)),(256,256),mode='bilinear',align_corners=False)[0].numpy()
        audit.near(restore_maps(raw,q),ref,'selftest independent interpolation',MAP_ATOL,MAP_RTOL)
        score,st,total=scores_from_saved(ref)
        audit.equal(score,float(ref.mean(0).max()),'selftest score exact')
        audit.equal(st,float(ref[0].max()),'selftest structural score exact')
        audit.require(np.array_equal(total,ref.mean(0)),'selftest mean exact')
    rejects=0
    for operation in [lambda:linear_quantile([], .95),lambda:restore_maps(np.ones((2,56,56)),np.ones((2,2))),
                      lambda:restore_maps(np.ones((2,55,56)),np.array([[0,1],[0,1]])),
                      lambda:scores_from_saved(np.zeros((2,256,256),dtype=np.float64)),lambda:child('/tmp/aaa','../escape')]:
        try:operation()
        except (AssertionError,ValueError):rejects+=1
    audit.equal(rejects,5,'selftest rejection cases')
    for shape in [(1000,1500),(511,777),(256,256)]:
        m=np.zeros(shape,dtype=bool)
        m[0,0]=True;m[-1,-1]=True;m[shape[0]//2,shape[1]//2]=True
        m[shape[0]//3:shape[0]//3+4,shape[1]//3:shape[1]//3+7]=True
        for condition in CONDS:
            gt,valid=transformed_gt(m,condition)
            base=cv2.resize(m.astype(np.float32),(256,256),interpolation=cv2.INTER_AREA)>0
            if condition in ['rot_p12','rot_m12','combined']:
                mat=cv2.getRotationMatrix2D((127.5,127.5),-12 if condition=='rot_m12' else 12,1)
                base=cv2.warpAffine(base.astype(np.uint8),mat,(256,256),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
            audit.require(np.array_equal(gt,base),'selftest GT positive support/rasterization')
            audit.equal(valid.shape,(256,256),'selftest valid geometry')
    rows=[]
    for cls in CLASSES:
        for label in [0,1]:
            for j in range(32):
                sid=f'{cls}/{label}/{j}'
                for arm in ARMS:
                    for condition in CONDS:
                        flag=bool(rng.integers(0,2))
                        rows.append(dict(class_name=cls,id=sid,label=label,arm=arm,condition=condition,alert=flag,structural_alert=flag))
    metrics,gates,worst=metrics_and_gates(rows)
    audit.equal(len(gates),144,'selftest gates')
    for control in ARMS[:-1]:
        boot=paired_bootstrap(rows,control)
        for label,k,metric in [(0,'FPR','FP'),(1,'FNR','FN')]:
            expected=(metrics['rtc']['pooled']['perturbed']['total'][metric]-metrics[control]['pooled']['perturbed']['total'][metric])/384
            audit.near(boot[k]['delta'],expected,'selftest clustered point')
            lo,hi=boot[k]['source_paired_95ci'];audit.require(lo<=hi,'selftest interval order')
    # Simple extreme trap: every candidate alert true and every comparator false.
    for r in rows:r['alert']=r['arm']=='rtc';r['structural_alert']=r['alert']
    metrics,gates,worst=metrics_and_gates(rows)
    boot=paired_bootstrap(rows,'space')
    audit.equal(boot['FPR'],{'delta':1.,'source_paired_95ci':[1.,1.]},'selftest positive FP direction')
    audit.equal(boot['FNR'],{'delta':-1.,'source_paired_95ci':[-1.,-1.]},'selftest negative FN direction')
    audit.equal(worst['rtc'],{'normal_any_FP':64,'anomaly_any_FN':0},'selftest worst sources')
    audit.require(not all(g['pass'] for g in gates),'selftest new normal FP disqualifies candidate')
    return {'status':'PASS_SYNTHETIC','checks':audit.checks,'numeric_values':audit.numeric_values,'max_errors':dict(audit.max_errors),
            'negative_cases':rejects,'real_images':0,'GT_files':0,'model_forwards':0,'GPU':0,'script_sha256':sha(__file__)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run');p.add_argument('--output');p.add_argument('--seconds',type=int,default=1200)
    p.add_argument('--selftest',action='store_true');p.add_argument('--selftest-receipt')
    args=p.parse_args()
    if args.selftest:
        result=selftest()
        if args.selftest_receipt:
            q=Path(args.selftest_receipt)
            if q.exists():raise FileExistsError('selftest receipt exists')
            save(q,result)
        print(json.dumps(result));return
    if not args.run or not args.output:p.error('--run and --output required')
    if not 0<args.seconds<=1800:p.error('CPU audit limit must be 1..1800 seconds')
    root=Path(args.run).resolve();out=Path(args.output).resolve()
    if out.exists():raise FileExistsError('audit output already exists; preserve earlier attempts')
    if out==root or out.is_relative_to(root/'source') or out.is_relative_to(root/'evaluation'):
        raise ValueError('audit output must be separate from sealed producer directories')
    out.mkdir(parents=True)
    shutil.copyfile(__file__,out/'audit_source.py')
    a=Audit(args.seconds)
    receipt={'status':'RUNNING','script_sha256':sha(__file__),'run_root':str(root),'producer_imports':False,
             'model_forwards':0,'GPU':0,'normalization_fit_changes':0,'threshold_changes':0}
    save(out/'receipt.json',receipt)
    try:
        contract,m,roles,rows,idx,pipeline=verify_inputs(root,a)
        training,checkpoints=audit_training(root,contract,roles,a)
        save(out/'training_review.json',training)
        cal=audit_calibration(root,roles,a)
        pred=audit_predictions(root,rows,cal,checkpoints,a)
        save(out/'prediction_review.json',pred)
        summary,metrics=audit_metrics(root,rows,idx,m,a)
        save(out/'metric_review.json',metrics)
        changes=audit_changes(root,contract,m,rows,idx,summary,a)
        save(out/'change_review.json',changes)
        a.rehash()
        save(out/'input_hashes.json',a.inputs)
        receipt.update(status='PASS',decision=metrics['decision'],checks=a.checks,numeric_values=a.numeric_values,
                       max_errors=dict(a.max_errors),input_files=len(a.inputs),query_maps=3584,
                       calibration_maps=160,normalization_maps=64,gates=144,
                       GT_unique_sources=changes['independent_native_mask_decodes'],GT_source_condition_pairs=changes['gt_source_condition_pairs'],
                       elapsed_seconds=time.monotonic()-a.start,
                       limits=['No independent training replay/per-step data ledger; lineage boundaries in training_review.',
                               'Only saved drift scalar algebra checked; no teacher/student feature tensors were saved.',
                               'GT rasterizer uses shared OpenCV nearest affine primitive; native support derived independently.',
                               'FP64 map reconstruction uses fixed atol=2e-6/rtol=2e-5 versus FP32 outputs; all saved-map image scores and strict alarm decisions checked exactly.',
                               'Smoke/preflight external to the formal attempt are not included in source-derived formal call counts.'])
        receipt['outputs_sha256']={x.name:sha(x) for x in out.iterdir() if x.is_file() and x.name!='receipt.json'}
        save(out/'receipt.json',receipt)
        print(json.dumps({k:receipt[k] for k in ['status','decision','checks','numeric_values','elapsed_seconds']}))
    except Exception as exc:
        error={'error':repr(exc),'traceback':traceback.format_exc(),'checks_completed':a.checks,'numeric_values_completed':a.numeric_values,
               'max_errors':dict(a.max_errors),'elapsed_seconds':time.monotonic()-a.start}
        save(out/'error.json',error)
        receipt.update(status='FAILED',**error)
        save(out/'receipt.json',receipt)
        raise


if __name__=='__main__':
    main()
