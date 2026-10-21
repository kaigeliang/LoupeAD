"""Explicitly authorized, one-GPU D026 developer pilot. Never loads confirmation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/p1'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    import cv2
    import faiss
    import numpy as np
    import torch
    from scipy.ndimage import gaussian_filter
    from PIL import Image
    from torchvision.transforms import functional as TF
    from run_diagnostic import load_frozen_model
    from trace_core import normalize_features, nearest, official_image_score
    from research.diagnostics.ad_upsampling import (
        cosine_nn, masked_nn, top1_score, SameAttention, bilinear_features)
    from research.diagnostics.spatial.geometry import Geometry
    from research.diagnostics.spatial.stages import StageBundle
    from research.diagnostics.spatial.evaluation import calibration_partition

    output = args.output.resolve()
    if not args.authorization or not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('A user command AND Slurm allocation are required')
    if output.exists() or ROOT / 'runs' not in output.parents:
        raise ValueError('Use a fresh directory under runs/')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU/MPS fallback')
    output.mkdir(parents=True)
    start = time.monotonic()
    count = 0
    up_count = 0
    torch.set_num_threads(8)
    faiss.omp_set_num_threads(8)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda:0'
    selection_file = ROOT/'research/outputs/p1_cpu_prep/selection_manifest.json'
    selection = json.loads(selection_file.read_text())
    prepared = json.loads((ROOT/'research/outputs/p1_cpu_prep/prepared_files.json').read_text())
    assert sha(selection_file) == prepared['selection_sha256']
    for item in prepared['files']:
        assert sha(ROOT/item['local_path']) == item['sha256'], item['local_path']
    pins = json.loads((ROOT/'research/outputs/p1_cpu_prep/asset_pins.json').read_text())
    assert sha(ROOT/pins['checkpoint']['local_path']) == pins['checkpoint']['sha256']
    for item in pins['code'][:2]:
        for name, expected in item['used_file_sha256'].items():
            assert sha(ROOT/item['local_path']/name) == expected, name
    anyup_source = json.loads((ROOT/'third_party/AnyUp/SOURCE.json').read_text())
    for name, expected in anyup_source['files'].items():
        assert sha(ROOT/'third_party/AnyUp'/name) == expected, name
    assert sha(ROOT/'weights/anyup_paper.pth') == '9d035c0f27114a6f32bdd3d8ed93b6cd39dad4b8f8bf94e69fddbfbf022901b2'
    partition = calibration_partition(selection)
    protocol = dict(decision='D027', parent_design='D026', user_command=args.authorization,
        status='RUNNING', slurm_job_id=os.environ['SLURM_JOB_ID'], hostname=__import__('socket').gethostname(),
        gpu=torch.cuda.get_device_name(0), gpu_uuid=str(getattr(torch.cuda.get_device_properties(0),'uuid','NOT_EXPOSED')),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), device=device, torch=torch.__version__,
        numpy=np.__version__, dtype='float32', tf32=False,
        classes=list(selection['classes']), reference_seed=17, k=4,
        resolutions=[448,672], query_only_scale=2, arms=['M0','M1','M2','M3','M4'],
        anyup_commit=anyup_source['commit'], anyup_checkpoint_sha256=sha(ROOT/'weights/anyup_paper.pth'),
        anyup_variant='paper; use_natten=False; no retraining',
        selection_sha256=sha(selection_file), partition=partition,
        budgets=dict(dino_image_forwards=720, anyup_image_forwards=230, wallclock_seconds=1500),
        extra_target_training=False, confirmation_decodes=0, training_updates=0,
        runtime_changes='None: Python>=3.10 and native torch.nn.RMSNorm required',
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'research/diagnostics/ad_upsampling.py',ROOT/'scripts/diagnostics/analyze_ad_upsampling.py']},
        metrics='post-export original-GT evaluator; no score/parameter selection',
        timing='synchronized float32, includes transfers; first-use cold start identified; no throughput claim')
    save(output/'protocol.json', protocol)
    sys.path.insert(0, str(ROOT/'third_party/AnyUp'))
    from anyup.model import AnyUp
    upsampler = AnyUp(use_natten=False).eval().requires_grad_(False)
    upsampler.load_state_dict(torch.load(ROOT/'weights/anyup_paper.pth', map_location='cpu', weights_only=True), strict=True)
    upsampler.to(device)
    bridge = SameAttention(upsampler)
    wrapper = load_frozen_model(device, {'smaller_edge':448})
    from src.utils import rotate_image, dists2map
    rows = []
    parity = []
    cache = output/'features'
    cache.mkdir()

    def budget():
        if count >= 720 or up_count >= 230 or time.monotonic()-start > 1500:
            raise RuntimeError('Finite pilot budget exhausted; no automatic restart')

    def timed(fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        timed.peak = torch.cuda.max_memory_allocated()
        return value, time.perf_counter()-t

    def extract(path, angle, short_edge):
        nonlocal count
        budget()
        t = time.perf_counter()
        rgb = cv2.cvtColor(cv2.imread(str(ROOT/'data/visa_p1/raw'/path)), cv2.COLOR_BGR2RGB)
        if angle:
            rgb = rotate_image(rgb, angle)
        pil = Image.fromarray(rgb)
        resized = TF.resize(pil, short_edge, interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
        raw = TF.to_tensor(resized)
        rh, rw = raw.shape[-2:]
        raw = raw[:, :rh-rh%14, :rw-rw%14]
        tensor = TF.normalize(raw, (.485,.456,.406), (.229,.224,.225))
        preprocessing = time.perf_counter()-t
        features, seconds = timed(lambda: wrapper.extract_features(tensor))
        count += 1
        h,w = raw.shape[-2]//14, raw.shape[-1]//14
        key = hashlib.sha256(f'{path}|{angle}|{short_edge}'.encode()).hexdigest()[:20]
        np.save(cache/f'{key}.npy', features)
        geo = dict(original_hw=list(rgb.shape[:2]), resized_hw=[rh,rw], crop_yxhw=[0,0,h*14,w*14],
                   native_hw=[h,w], map_hw=list(rgb.shape[:2]), map_frame='original')
        save(cache/f'{key}.json',dict(image=path,angle=angle,short_edge=short_edge,geometry=geo,
            features_sha256=sha(cache/f'{key}.npy'), preprocessing_seconds=preprocessing, encoder_seconds=seconds))
        return features, tensor, geo, preprocessing, seconds

    def export(arm, image, cls, role, grid_scores, geo, timing, pre_mask=None, checks=None):
        t = time.perf_counter()
        native = np.asarray(grid_scores, dtype=np.float64)
        prepost = cv2.resize(native, (geo['original_hw'][1],geo['original_hw'][0]), interpolation=cv2.INTER_LINEAR)
        post = gaussian_filter(prepost, sigma=4)
        post_seconds = time.perf_counter()-t
        score = top1_score(native)
        ident = hashlib.sha256(image.encode()).hexdigest()[:16]
        folder = output/'stages'/arm/cls/ident
        maps = dict(native=native,prepost=prepost,post=post)
        if pre_mask is not None:
            maps['native_pre_mask'] = np.asarray(pre_mask,dtype=np.float64)
        bundle = StageBundle('anomalydino', image, cls, role, Geometry(**geo), score, maps,
            dict(arm=arm, readout='native masked full grid top1%' if arm=='M0' else 'intervention grid top1%',
                 top_count=max(1,int(native.size*.01)), input_short_edge=672 if arm=='M4' else 448))
        bundle.export(folder)
        row = dict(arm=arm,image=image,class_name=cls,role=role,score=score,folder=str(folder.relative_to(output)),
                   grid=list(native.shape),timing=dict(timing,post_seconds=post_seconds),
                   gpu_peak_bytes=timing['gpu_peak_bytes'],checks=checks)
        rows.append(row)

    try:
        with torch.inference_mode():
            for cls, spec in selection['classes'].items():
                banks = {}
                bank_info = {}
                refs = spec['references']['17']['4']
                for res in [448,672]:
                    feats=[];ref_timing=[];t=time.perf_counter()
                    for ref in refs:
                        for angle in [0,45,90,135,180,225,270,315]:
                            f,_,_,prep,enc=extract(ref,angle,res)
                            feats.append(f);ref_timing.append(dict(image=ref,angle=angle,preprocessing_seconds=prep,encoder_seconds=enc))
                    bank=np.concatenate(feats)
                    banks[res]=torch.nn.functional.normalize(torch.from_numpy(bank).to(device),dim=1)
                    bank_info[res]=dict(count=len(bank),bytes=int(bank.nbytes),build_wall_seconds=time.perf_counter()-t,
                                        reference_ids=refs,views=ref_timing)
                save(output/f'bank_{cls}.json',bank_info)
                paths=spec['queries']['normal']+spec['queries']['anomaly']+spec['calibration']
                for idx,image in enumerate(paths):
                    role=next(role for role, ids in partition[cls].items() if image in ids)
                    f,tensor,geo,prep,enc=extract(image,0,448)
                    h,w=geo['native_hw']
                    encoder_peak=timed.peak
                    mask_start=time.perf_counter()
                    np.random.seed(0)
                    keep=wrapper.compute_background_mask(f,(h,w),threshold=10,masking_type=True).reshape(h,w)
                    mask_seconds=time.perf_counter()-mask_start
                    q=torch.from_numpy(f).to(device)
                    mask=torch.from_numpy(keep).to(device)
                    rawd,raw_seconds=timed(lambda: cosine_nn(q,banks[448],bank_normalized=True))
                    raw_peak=timed.peak
                    d0,nn0=timed(lambda: masked_nn(q,banks[448],mask,bank_normalized=True))
                    native_peak=timed.peak
                    # Independent official FAISS and original dists2map on first image in EACH class.
                    if idx==0:
                        fd,_=nearest(normalize_features(banks[448].cpu().numpy()),normalize_features(f))
                        err=float(np.max(np.abs(fd-rawd.cpu().numpy())))
                        official=official_image_score(fd,keep)
                        native=d0.cpu().numpy().reshape(h,w).astype(np.float64)
                        ours=gaussian_filter(cv2.resize(native,(geo['original_hw'][1],geo['original_hw'][0])),sigma=4)
                        original=dists2map(np.where(keep,fd.reshape(h,w),0).astype(np.float64),tuple(geo['original_hw'])+(3,))
                        check=dict(class_name=cls,image=image,nn_abs_max=err,score_error=abs(official-top1_score(native)),
                                   post_abs_max=float(np.abs(ours-original).max()),tolerance=2e-5)
                        if max(check['nn_abs_max'],check['score_error'],check['post_abs_max'])>2e-5:
                            raise RuntimeError(f'Native parity failed: {check}')
                        parity.append(check);save(output/'native_parity.json',parity)
                    base=dict(preprocessing_seconds=prep,encoder_seconds=enc,mask_seconds=mask_seconds,
                              gpu_peak_bytes=max(encoder_peak,native_peak),native_full_nn_diagnostic_seconds=raw_seconds,
                              nn_seconds=nn0,bank_items=bank_info[448]['count'],bank_bytes=bank_info[448]['bytes'])
                    export('M0',image,cls,role,d0.cpu().numpy().reshape(h,w),geo,base,rawd.cpu().numpy().reshape(h,w))
                    dense_mask=mask.repeat_interleave(2,0).repeat_interleave(2,1)
                    dense_geo=dict(geo,native_hw=[h*2,w*2])
                    fq,up1=timed(lambda: bilinear_features(q,(h,w)))
                    peak1=timed.peak
                    d1,nn1=timed(lambda: masked_nn(fq,banks[448],dense_mask,bank_normalized=True))
                    export('M1',image,cls,role,d1.cpu().numpy().reshape(h*2,w*2),dense_geo,
                           dict(base,upsampling_seconds=up1,nn_seconds=nn1,gpu_peak_bytes=max(encoder_peak,peak1,timed.peak)))
                    budget();bridge.arm(rawd)
                    dense,up2=timed(lambda: upsampler(tensor[None].to(device),q.T.reshape(1,-1,h,w),output_size=(2*h,2*w)))
                    peak2=timed.peak
                    up_count+=1
                    fq=dense[0].permute(1,2,0).reshape(-1,q.shape[-1])
                    d2,nn2=timed(lambda: masked_nn(fq,banks[448],dense_mask,bank_normalized=True))
                    nn2_peak=timed.peak
                    d3=bridge.weighted_scores.reshape(2*h,2*w).masked_fill(~dense_mask,0)
                    export('M2',image,cls,role,d2.cpu().numpy().reshape(h*2,w*2),dense_geo,
                           dict(base,upsampling_seconds=up2,nn_seconds=nn2,gpu_peak_bytes=max(encoder_peak,peak2,nn2_peak)),checks=bridge.checks)
                    export('M3',image,cls,role,d3.cpu().numpy(),dense_geo,
                           dict(base,upsampling_seconds=up2,nn_seconds=raw_seconds,gpu_peak_bytes=max(encoder_peak,raw_peak,peak2),
                                cost_note='standalone includes same-W guidance and unused feature output; shared timing copied, not free'),checks=bridge.checks)
                    f4,_,geo4,prep4,enc4=extract(image,0,672)
                    encoder4_peak=timed.peak
                    mask_start=time.perf_counter()
                    np.random.seed(0)
                    keep4=wrapper.compute_background_mask(f4,tuple(geo4['native_hw']),threshold=10,masking_type=True)
                    mask4_seconds=time.perf_counter()-mask_start
                    d4,nn4=timed(lambda: masked_nn(torch.from_numpy(f4).to(device),banks[672],torch.as_tensor(keep4,device=device),bank_normalized=True))
                    export('M4',image,cls,role,d4.cpu().numpy().reshape(geo4['native_hw']),geo4,
                           dict(preprocessing_seconds=prep4,encoder_seconds=enc4,mask_seconds=mask4_seconds,nn_seconds=nn4,
                                gpu_peak_bytes=max(encoder4_peak,timed.peak),
                                bank_items=bank_info[672]['count'],bank_bytes=bank_info[672]['bytes']))
                    save(output/'progress.json',dict(status='RUNNING',class_name=cls,class_completed=idx+1,
                        class_total=len(paths),records=len(rows),dino_forwards=count,anyup_forwards=up_count,
                        elapsed_seconds=time.monotonic()-start))
                    print(json.dumps(dict(class_name=cls,done=idx+1,total=len(paths),seconds=round(time.monotonic()-start,1))),flush=True)
                save(output/'scores.json',rows)
                del banks
            assert len(rows)==224*5 and len(parity)==4
            save(output/'completion.json',dict(status='GPU_SCORING_COMPLETE_AWAITING_EVALUATION',records=len(rows),
                dino_forwards=count,anyup_forwards=up_count,elapsed_seconds=time.monotonic()-start,
                training_updates=0,confirmation_decodes=0,gt_mask_decodes=0))
    except BaseException as exc:
        save(output/'partial_scores.json',rows)
        save(output/'failure.json',dict(type=type(exc).__name__,error=str(exc),dino_forwards=count,
            anyup_forwards=up_count,elapsed_seconds=time.monotonic()-start,automatic_restart=False))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorization',required=True)
    parser.add_argument('--output',required=True,type=Path)
    run(parser.parse_args())
