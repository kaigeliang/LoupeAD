"""Bounded Stage A: prepare -> infer -> fit -> evaluate. Never reads real test/GT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.course.common import read, save, sha, key
PFILE = ROOT/'research/outputs/probe_detectability_v1/protocol.json'
CORE = ROOT/'research/diagnostics/probe_detectability.py'
RECOVERY = ROOT/'research/outputs/probe_detectability_v1/execution_recovery.json'


def require(x, message):
    if not x:
        raise RuntimeError(message)


def source_seal():
    paths = (Path(__file__), CORE, PFILE, RECOVERY,
             ROOT/'research/diagnostics/probe_detectability_eval.py',
             ROOT/'scripts/research/run_backbone_real_defects.py',
             ROOT/'research/course/common.py', ROOT/'research/course/models.py',
             ROOT/'research/course/source_snapshots.json')
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def check_recovery(a, m):
    import numpy as np
    r=read(RECOVERY);old=Path(r['prior_root']);hist=Path(r['historical_root'])
    require(sha(PFILE)==r['original_protocol_sha256'],'Scientific protocol changed')
    require(sha(old/'inference/failure.json')==r['prior_failure_sha256'],'Prior failure changed')
    require(read(old/'inference/failure.json')['forwards']==34,'Prior forward count differs')
    require(not list((old/'inference/arrays').iterdir()),'Prior experiment outputs unexpectedly exist')
    require(sha(hist/'receipt.json')==r['historical_receipt_sha256'],'Historical receipt changed')
    hr=read(hist/'receipt.json')
    require(hr['weight_sha256']==r['historical_weight_sha256'],'Historical backbone mismatch')
    old_m=read(old/'manifest.json')
    require(m==old_m,'Recovery input selection differs')
    for s in m['parity']:
        spec=r['parity'][s['image']];path=hist/spec['raw_keep_relative_path']
        require(sha(path)==spec['sha256']==hr['files'][spec['raw_keep_relative_path']],'Historical parity file mismatch')
        with np.load(path) as z:
            require(z['raw_17'].shape==(32,32) and z['keep'].shape==(32,32),'Bad parity arrays')
        if spec['feature_sha256']:
            fp=a.assets/'runs/course_p1p2_v1/features/common448'/(key(s['image']+'|0')+'.npz')
            require(sha(fp)==spec['feature_sha256'],'Historical feature mismatch')
            with np.load(fp) as z: require(z['features'].shape==(1024,384),'Bad parity features')
    return r


def prepare(a, p):
    from PIL import Image
    require(not a.output.exists(), 'Fresh output required')
    source = ROOT/p['source_manifest']; metrics = ROOT/p['metrics']
    require(sha(source) == p['source_manifest_sha256'], 'Source manifest mismatch')
    require(sha(metrics) == p['metrics_sha256'], 'Threshold source mismatch')
    m, met = read(source), read(metrics)[p['baseline']]
    samples, references, parity, thresholds = [], {}, [], {}
    for cls in p['classes']:
        exclude = {r for ss in m['classes'][cls]['references'].values() for rr in ss.values() for r in rr}
        eligible = [s for s in m['samples'] if s['class_name'] == cls and s['role'] == 'train'
                    and s['label'] == 0 and not s['mask'] and s['image'] not in exclude]
        eligible.sort(key=lambda s: hashlib.sha256(f"{p['selection']['salt']}|{cls}|{s['image']}".encode()).hexdigest())
        require(len(eligible) >= 16, 'Insufficient eligible normals')
        for i, s in enumerate(eligible[:16]):
            samples.append(dict(image=s['image'], class_name=cls, role='fit' if i < 8 else 'screen'))
        references[cls] = m['classes'][cls]['references']['17']['4']
        for image in m['classes'][cls]['calibration'][:2]:
            parity.append(dict(image=image, class_name=cls, role='parity'))
        thresholds[cls] = {k: met[cls][k] for k in ('threshold', 'map_threshold')}
    all_inputs = samples+parity+[dict(image=im, class_name=cls, role='reference')
                                for cls, ims in references.items() for im in ims]
    seen = set()
    for row in all_inputs:
        f = a.data/row['image']; row['sha256'] = sha(f)
        require(row['sha256'] not in seen, 'Content duplicate across selected roles')
        seen.add(row['sha256'])
        with Image.open(f) as img:
            row['native_wh'] = list(img.size); img.convert('RGB').load()
    require(len(samples) == 32 and len(all_inputs) == 44, 'Input count mismatch')
    a.output.mkdir(parents=True)
    save(a.output/'manifest.json', dict(samples=samples, references=references, parity=parity,
         inputs=all_inputs, thresholds=thresholds, protocol_sha256=sha(PFILE)))
    recovery=check_recovery(a,read(a.output/'manifest.json'))
    save(a.output/'preflight.json', dict(status='CPU_PREFLIGHT_PASS', source_seal=source_seal(),
         manifest_sha256=sha(a.output/'manifest.json'), normal_input_files=44,
         new_normal_probe_budget=32, original_calibration_budget=200,
         real_test_images_accessed=0, ground_truth_accessed=False, expected_forwards=900,
         recovery_sha256=sha(RECOVERY),effective_cumulative_forwards=934))
    print('CPU_PREFLIGHT_PASS', flush=True)


def authenticate(a):
    pre = read(a.output/'preflight.json')
    require(pre['source_seal'] == source_seal(), 'Frozen source changed')
    require(pre['manifest_sha256'] == sha(a.output/'manifest.json'), 'Manifest changed')
    m = read(a.output/'manifest.json')
    for s in m['inputs']:
        require(sha(a.data/s['image']) == s['sha256'], 'Source RGB changed')
    check_recovery(a,m)
    return m


def infer(a, p):
    start = time.monotonic(); m = authenticate(a)
    out = a.output/'inference'; require(not out.exists(), 'No overwrites or automatic retries')
    os.environ['XFORMERS_DISABLED'] = '1'
    os.environ['OMP_NUM_THREADS'] = '2'
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    from scipy.ndimage import gaussian_filter
    from research.diagnostics.probe_detectability import canonical, anchors, edited, local_measure
    from research.course.models import top_score
    from scripts.research.run_backbone_real_defects import pinned_sources
    torch.set_num_threads(2); cv2.setNumThreads(1); torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    require(torch.cuda.is_available(), 'CUDA required')
    uuid = subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    require(uuid == p['compute']['gpu_uuid'], 'GPU mismatch')
    pins = pinned_sources(a.assets)
    sys.path[:0] = [str(a.assets/'third_party'/x) for x in ('dinov2','AnomalyDINO')]
    from dinov2.hub.backbones import dinov2_vits14
    from src.backbones import DINOv2Wrapper
    from src.utils import rotate_image
    weight = a.assets/'weights/dinov2_vits14_pretrain.pth'
    require(sha(weight) == p['model']['weight_sha256'], 'Weight mismatch')
    model = dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
    model = model.eval().requires_grad_(False).cuda()
    out.mkdir(); (out/'arrays').mkdir()
    count, rows, diagnostics, parities, bases = 0, [], [], [], []

    def feature(rgb):
        nonlocal count
        require(count < 900 and time.monotonic()-start < 1800, 'Compute budget exhausted')
        x = TF.normalize(TF.to_tensor(rgb), (.485,.456,.406), (.229,.224,.225))[None].cuda()
        with torch.inference_mode():
            f = model.get_intermediate_layers(x)[0][0]
        count += 1
        require(tuple(f.shape) == (1024,384) and torch.isfinite(f).all(), 'Bad encoder output')
        require(torch.cuda.max_memory_allocated() <= p['compute']['max_allocated_bytes'], 'Memory budget exceeded')
        return f

    def score(rgb, bank):
        f = feature(rgb)
        np.random.seed(0)
        keep = DINOv2Wrapper.compute_background_mask(None, f.cpu().numpy(), (32,32), threshold=10, masking_type=True).reshape(32,32)
        q = F.normalize(f, dim=1)
        with torch.inference_mode():
            vals, ids = [], []
            for chunk in q.split(128):
                v, ix = (chunk@bank.T).max(1); vals.append((1-v).clamp_min(0)); ids.append(ix)
            d = torch.cat(vals).reshape(32,32).cpu().numpy()
        native = np.where(keep,d,0).astype(np.float64)
        amap = gaussian_filter(cv2.resize(native,(448,448)),sigma=4).astype(np.float32)
        raw = gaussian_filter(cv2.resize(d.astype(np.float64),(448,448)),sigma=4).astype(np.float32)
        return dict(features=f.cpu().numpy(), raw=d, keep=keep, map=amap, raw_map=raw,
                    score=top_score(native), matches=torch.cat(ids).reshape(32,32).cpu().numpy())

    try:
        for cls in p['classes']:
            ref_features=[]
            for image in m['references'][cls]:
                rgb=canonical(np.asarray(Image.open(a.data/image).convert('RGB')))
                for angle in p['model']['angles']:
                    ref_features.append(feature(rotate_image(rgb,angle) if angle else rgb))
            bank=F.normalize(torch.cat(ref_features),dim=1); del ref_features
            for item in [s for s in m['parity'] if s['class_name']==cls]:
                rgb=canonical(np.asarray(Image.open(a.data/item['image']).convert('RGB')))
                result=score(rgb,bank)
                old=a.assets/'runs/course_p1p2_v1/features/common448'/(key(item['image']+'|0')+'.npz')
                recovery=read(RECOVERY);spec=recovery['parity'][item['image']]
                ferr=None
                if spec['feature_sha256']:
                    with np.load(old) as z:
                        ferr=float(np.max(np.abs(z['features']-result['features'])))
                with np.load(Path(recovery['historical_root'])/spec['raw_keep_relative_path']) as z:
                    rawerr=float(np.max(np.abs(z['raw_17']-result['raw'])))
                    keepeq=bool(np.array_equal(z['keep'],result['keep']))
                q=result['features'][:8].astype(np.float64);q/=np.linalg.norm(q,axis=1,keepdims=True)
                bb=bank.cpu().numpy().astype(np.float64);bb/=np.linalg.norm(bb,axis=1,keepdims=True)
                err=float(np.max(np.abs(np.maximum(0,1-(q@bb.T).max(1))-result['raw'].reshape(-1)[:8])))
                require((ferr is None or ferr<=2e-5) and err<=2e-5 and rawerr<=2e-5 and keepeq,'Parity failed')
                parities.append(dict(image=item['image'],feature_max_abs=ferr,distance_max_abs=err,full_grid_distance_max_abs=rawerr,keep_equal=keepeq))
            for source in [s for s in m['samples'] if s['class_name']==cls]:
                image=source['image']; original=np.asarray(Image.open(a.data/image).convert('RGB')).copy()
                rgb=canonical(original); base=score(rgb,bank); spots=anchors(base['keep'])
                baseid=key(image); np.savez_compressed(out/'arrays'/(baseid+'_base.npz'),
                    raw=base['raw'],keep=base['keep'],matches=base['matches'],rgb=rgb)
                bases.append(dict(**source,anchors=spots,score=base['score'],kept_fraction=float(base['keep'].mean())))
                shamrgb=canonical(edited(original,spots[0],'sham',0,image)[0]);sham=score(shamrgb,bank)
                shamerr=float(np.max(np.abs(sham['map']-base['map'])))
                require(np.array_equal(rgb,shamrgb) and shamerr<=1e-6 and abs(sham['score']-base['score'])<=1e-6,'Sham failed')
                diagnostics.append(dict(image=image,sham_map_max_abs=shamerr,sham_score_abs=abs(sham['score']-base['score'])))
                for spot in spots:
                    for family,amps in [('line',[8,16]),('chroma',[8,16]),('challenge',[.5,1.])]:
                        for amp in amps:
                            native,meta=edited(original,spot,family,amp,image);editrgb=canonical(native)
                            pred=score(editrgb,bank)
                            rowid=f'{baseid}_p{spot["anchor"]}_{family}_{amp:g}'
                            np.savez_compressed(out/'arrays'/(rowid+'.npz'),raw=pred['raw'],keep=pred['keep'],matches=pred['matches'])
                            measure=local_measure(rgb,editrgb,base['map'],pred['map'],base['raw_map'],pred['raw_map'],
                                base['score'],pred['score'],spot,m['thresholds'][cls]['threshold'],m['thresholds'][cls]['map_threshold'])
                            rows.append(dict(**source,id=rowid,anchor=spot['anchor'],valid=spot['valid'],box=spot['box'],
                                family=family,amplitude=amp,score=pred['score'],**meta,**measure,
                                native_edit_sha256=hashlib.sha256(native.tobytes()).hexdigest(),canonical_sha256=hashlib.sha256(editrgb.tobytes()).hexdigest(),
                                mask_changed_fraction=float(np.mean(base['keep']!=pred['keep'])),nn_changed_fraction=float(np.mean(base['matches']!=pred['matches']))))
                print(json.dumps(dict(class_name=cls,image=image,role=source['role'],forwards=count)),flush=True)
            del bank
            torch.cuda.empty_cache()
        require(count==900 and len(rows)==768,'Incomplete run')
        require(sha(weight)==p['model']['weight_sha256'],'Weight changed')
        save(out/'probes.json',[r for r in rows if r['family']!='challenge'])
        save(out/'challenges.json',[r for r in rows if r['family']=='challenge'])
        save(out/'bases.json',bases)
        require(time.monotonic()-start <= p['compute']['max_wall_seconds'], 'Final wall budget exhausted')
        require(torch.cuda.max_memory_allocated() <= p['compute']['max_allocated_bytes'], 'Final memory budget exceeded')
        save(out/'receipt.json',dict(status='INFERENCE_COMPLETE',forwards=count,wall_seconds=time.monotonic()-start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_uuid=uuid,timing='shared',training_updates=0,
            recovery_sha256=sha(RECOVERY),prior_failed_forwards=34,cumulative_forwards=count+34,
            source_seal=source_seal(),manifest_sha256=sha(a.output/'manifest.json'),source_pins=pins,
            parity=parities,sham=diagnostics,torch=torch.__version__,runtime={n:__import__(n).__version__ for n in ('numpy','scipy','cv2','PIL')},
            files={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()}))
        print('INFERENCE_COMPLETE',flush=True)
    except Exception as exc:
        save(out/'failure.json',dict(status='FAILED_STOP',error=str(exc),forwards=count,source_seal=source_seal()))
        raise


def checked_rows(a, probe_only=False):
    rec=read(a.output/'inference/receipt.json')
    require(rec['source_seal']==source_seal(),'Source changed after infer')
    for path,digest in rec['files'].items():
        require(sha(a.output/'inference'/path)==digest,'Inference evidence changed')
    rows=read(a.output/'inference/probes.json')
    if not probe_only:
        rows+=read(a.output/'inference/challenges.json')
    return rows


def fit(a,p):
    rows=checked_rows(a,probe_only=True);dest=a.output/'fit.json';require(not dest.exists(),'Fit already sealed')
    # Challenge values and screen observations never contribute to the fit.
    rows=[r for r in rows if r['role']=='fit' and r['family'] in p['edit']['families'] and r['valid'] and r['informative']]
    pools={}
    for cls in p['classes']:
        for fam in p['edit']['families']:
            for amp in p['edit']['amplitudes']:
                pools[f'{cls}|{fam}|{amp:g}']=[r['response'] for r in rows if r['class_name']==cls and r['family']==fam and r['amplitude']==amp]
    save(dest,dict(pools=pools,source_seal=source_seal(),inference_sha256=sha(a.output/'inference/receipt.json'),
                  accessed_for_fit='fit probe rows only; challenge and screen excluded',created_unix=time.time()))
    print('FIT_SEALED',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','infer','fit','evaluate'])
    ap.add_argument('--output',required=True,type=Path);ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--assets',required=True,type=Path);a=ap.parse_args();p=read(PFILE)
    if a.stage=='evaluate':
        from research.diagnostics.probe_detectability_eval import evaluate
        evaluate(a,p,checked_rows(a),source_seal())
    else:
        {'prepare':prepare,'infer':infer,'fit':fit}[a.stage](a,p)


if __name__=='__main__':
    main()
