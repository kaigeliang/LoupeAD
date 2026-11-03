"""Frozen bounded local transfer screen: prepare, infer, analyze. No automatic retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.course.common import read, save, sha, key
P = ROOT / 'research/outputs/probe_transfer_v1'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def source_files():
    return [P/'protocol.json', P/'prior_probe_exclusions.json', P/'protocol.md',
            ROOT/'research/diagnostics/probe_transfer.py', Path(__file__),
            ROOT/'research/course/common.py', ROOT/'research/course/models.py',
            ROOT/'research/course/source_snapshots.json', ROOT/'scripts/research/run_backbone_real_defects.py',
            ROOT/'research/outputs/course_p1p2/manifest.json', ROOT/'research/outputs/course_p1p2/metrics_by_class.json']


def verify_seal(output):
    seal=read(P/'freeze.json')
    require(sha(output/'manifest.json')==seal['manifest_sha256'], 'Input seal mismatch')
    for rel,expected in seal['sources'].items():
        require(sha(ROOT/rel)==expected, 'Frozen source changed: '+rel)


def prepare(args, p):
    import numpy as np
    from PIL import Image
    require(not args.output.exists(), 'Fresh output required')
    source = ROOT/'research/outputs/course_p1p2/manifest.json'
    require(sha(source) == p['source_manifest_sha256'], 'Historical manifest changed')
    metrics = ROOT/'research/outputs/course_p1p2/metrics_by_class.json'
    require(sha(metrics) == p['metrics_sha256'], 'Historical thresholds changed')
    m = read(source)
    excluded = set(s['image'] for s in read(P/'prior_probe_exclusions.json')['samples'])
    for c in m['classes'].values():
        for seed in c['references'].values():
            for refs in seed.values():
                excluded.update(refs)
    cache = {}
    def identity(image):
        if image not in cache:
            with Image.open(args.data/image) as im:
                rgb = np.array(im.convert('RGB'))
            cache[image] = dict(image=image, sha256=sha(args.data/image), native_wh=[rgb.shape[1], rgb.shape[0]],
                                rgb_sha256=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest())
        return dict(cache[image])
    exclusion_ids = [identity(i) for i in sorted(excluded)]
    blocked_bytes = {s['sha256'] for s in exclusion_ids}
    blocked_rgb = {s['rgb_sha256'] for s in exclusion_ids}
    refs, parities, selected = {}, {}, []
    seen_bytes, seen_rgb = set(blocked_bytes), set(blocked_rgb)
    order = lambda s: hashlib.sha256((p['selection_salt']+'|'+s['image']).encode()).hexdigest()
    for cls in p['classes']:
        refs[cls] = [identity(i) for i in m['classes'][cls]['references']['17']['4']]
        candidates = sorted([s for s in m['samples'] if s['class_name'] == cls and s['role']=='train' and s['label']==0 and s['image'] not in excluded], key=order)
        n = 0
        for s in candidates:
            row = identity(s['image'])
            if row['sha256'] in seen_bytes or row['rgb_sha256'] in seen_rgb:
                continue
            seen_bytes.add(row['sha256']); seen_rgb.add(row['rgb_sha256'])
            row.update(class_name=cls, role='fit' if n < p['fit_per_class'] else 'screen', original_role='train')
            selected.append(row); n += 1
            if n == p['fit_per_class']+p['screen_per_class']:
                break
        require(n == 24, 'Insufficient eligible normal sources')
        pars = sorted([s for s in m['samples'] if s['class_name']==cls and s['role']=='calibration' and s['label']==0], key=order)[:2]
        parities[cls] = []
        for s in pars:
            row = identity(s['image'])
            require(row['sha256'] not in seen_bytes and row['rgb_sha256'] not in seen_rgb, 'Parity source overlap')
            seen_bytes.add(row['sha256']); seen_rgb.add(row['rgb_sha256'])
            historical = args.assets/'runs/course_p1p2_v1/predictions/ad_common448_k4_s17'/cls/(key(s['image'])+'.json')
            h = read(historical)
            require(h['image']==s['image'], 'Historical parity identity')
            row.update(historical_score=h['score'], historical_prediction_sha256=sha(historical))
            parities[cls].append(row)
    save(args.output/'manifest.json', dict(samples=selected, references=refs, parities=parities, exclusions=exclusion_ids,
         protocol_sha256=sha(P/'protocol.json'), original_manifest_sha256=sha(source), status='CPU_PREPARED',
         exposure='Normal development sources; prior probe and reference overlap excluded by ID/bytes/decoded pixels. Acquisition groups unknown.'))
    save(args.output/'preflight.json', dict(status='PASS', forward_count=0, sources=len(selected), reference_sources=16, parity_sources=8,
         excluded_sources=len(exclusion_ids), decoded_sources=len(cache), manifest_sha256=sha(args.output/'manifest.json')))
    print(json.dumps(read(args.output/'preflight.json')), flush=True)


class ForwardLedger:
    """Reserve before CUDA call; fsync reservation so failed attempts remain charged."""
    def __init__(self, path, cap):
        self.path, self.cap = Path(path), cap
        require(not self.path.exists(), 'No automatic replay of an existing ledger')
        self.f = self.path.open('x'); self.count = 0
    def reserve(self, identity):
        require(self.count < self.cap, 'HARD_FORWARD_CAP')
        self.count += 1
        self.f.write(json.dumps(dict(n=self.count, identity=identity, reserved_unix=time.time()))+'\n')
        self.f.flush(); os.fsync(self.f.fileno())


def infer(args, p):
    import fcntl
    import numpy as np
    from PIL import Image
    out = args.output
    lock = (out/'job.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(not (out/'inference').exists(), 'Fresh inference required; no automatic recovery')
    m = read(out/'manifest.json'); seal = read(P/'freeze.json')
    require(sha(out/'manifest.json') == seal['manifest_sha256'], 'Input seal mismatch')
    for rel, expected in seal['sources'].items():
        require(sha(ROOT/rel)==expected, 'Frozen source changed: '+rel)
    require(sha(P/'protocol.json')==m['protocol_sha256'], 'Protocol identity')
    for row in m['samples'] + [v for group in (m['references'],m['parities']) for values in group.values() for v in values]:
        require(sha(args.data/row['image'])==row['sha256'], 'Input changed: '+row['image'])
    weights = args.assets/'weights/dinov2_vits14_pretrain.pth'
    require(sha(weights)==p['weight_sha256'], 'Weight identity')
    from scripts.research.run_backbone_real_defects import pinned_sources
    sources = pinned_sources(args.assets)
    os.environ['XFORMERS_DISABLED']='1'
    import cv2
    import torch
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    from research.course.models import top_score
    from research.diagnostics.probe_transfer import canonical, anchors, edited, map_from_grid, describe, clean_controls
    torch.set_num_threads(2); cv2.setNumThreads(1); torch.manual_seed(17); np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
    uuid=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    require(uuid==p['gpu_uuid'], 'Unexpected GPU UUID')
    sys.path[:0]=[str(args.assets/'third_party'/n) for n in ('dinov2','AnomalyDINO')]
    from dinov2.hub.backbones import dinov2_vits14
    from src.backbones import DINOv2Wrapper
    from src.utils import rotate_image
    model=dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    model=model.eval().requires_grad_(False).cuda()
    target=out/'inference'; target.mkdir()
    ledger=ForwardLedger(out/'forward_ledger.jsonl',p['forward_hard_cap'])
    start=time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(RuntimeError('WALL_CAP')))
    signal.alarm(p['wall_seconds'])
    save(target/'environment.json',dict(gpu_uuid=uuid,torch=torch.__version__,numpy=np.__version__,pid=os.getpid(),
         source_commit=(ROOT/'RUN_COMMIT').read_text().strip() if (ROOT/'RUN_COMMIT').exists() else subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
         weight_sha256=sha(weights),third_party=sources,freeze_sha256=sha(P/'freeze.json'),timing='shared'))
    def rgb(image):
        with Image.open(args.data/image) as im:
            return np.asarray(im.convert('RGB')).copy()
    def feature(x, identity):
        tensor=TF.normalize(TF.to_tensor(x),[.485,.456,.406],[.229,.224,.225])[None].cuda()
        ledger.reserve(identity)
        with torch.inference_mode():
            result=model.get_intermediate_layers(tensor)[0][0]
        torch.cuda.synchronize()
        require(bool(torch.isfinite(result).all()), "NONFINITE_FEATURE")
        return result
    def grid(f, bank):
        q=F.normalize(f,dim=-1)
        vals=[]
        for piece in q.split(128):
            vals.append((1-(piece@bank.T).max(dim=1).values).clamp_min(0))
        result=torch.cat(vals).cpu().numpy().reshape(32,32)
        require(bool(np.isfinite(result).all()), 'NONFINITE_GRID')
        return result
    def mask(f):
        np.random.seed(0)
        return DINOv2Wrapper.compute_background_mask(None,f.cpu().numpy(),(32,32),threshold=10,masking_type=True).reshape(32,32)
    thresholds=read(ROOT/'research/outputs/course_p1p2/metrics_by_class.json')['ad_common448_k4_s17']
    parity=[]; sham_max=0.
    try:
        for cls in p['classes']:
            bf=[]
            for row in m['references'][cls]:
                base=canonical(rgb(row['image']))
                for angle in p['rotations']:
                    bf.append(feature(np.asarray(rotate_image(base,angle)) if angle else base,f'reference|{row["image"]}|{angle}'))
            bank=F.normalize(torch.cat(bf),dim=-1); del bf
            for row in m['parities'][cls]:
                f=feature(canonical(rgb(row['image'])),f'parity|{row["image"]}')
                raw=grid(f,bank); keep=mask(f)
                score=top_score(np.where(keep,raw,0))
                double_q=F.normalize(f[:8].double(),dim=-1); double_b=F.normalize(bank.double(),dim=-1)
                precise=(1-(double_q@double_b.T).max(dim=1).values).clamp_min(0).cpu().numpy()
                err=float(np.max(np.abs(raw.flatten()[:8]-precise)))
                parity.append(dict(image=row['image'],score=score,historical=row['historical_score'],historical_error=abs(score-row['historical_score']),fp64_error=err))
                require(max(err,abs(score-row['historical_score']))<=p['parity_tolerance'],'PARITY_FAILED')
                del double_b, double_q
            for row in [s for s in m['samples'] if s['class_name']==cls]:
                image=row['image']; native=rgb(image); base=canonical(native)
                f=feature(base,f'clean|{image}'); keep=mask(f); raw=grid(f,bank)
                amap=map_from_grid(raw,keep); score=top_score(np.where(keep,raw,0))
                aa=anchors(keep)
                sham=grid(feature(base.copy(),f'sham|{image}'),bank)
                error=float(np.max(np.abs(sham-raw))); sham_max=max(sham_max,error)
                require(error<=p['sham_tolerance'],'SHAM_FAILED')
                raws=[raw,sham]; edits=[]; records=[]
                for a in aa:
                    ac=clean_controls(base,amap,a,score,thresholds[cls]['threshold'],thresholds[cls]['map_threshold'],keep)
                    measures=[]
                    for family,amp in p['probes']+p['challenges']:
                        im,meta=edited(native,a,family,amp,image); can=canonical(im)
                        eg=grid(feature(can,f'edit|{image}|{a["anchor"]}|{family}|{amp}'),bank)
                        em=map_from_grid(eg,keep)
                        measured=describe(base,can,amap,em,a,meta['clipped_fraction'])
                        raws.append(eg); edits.append(dict(anchor=a['anchor'],family=family,amplitude=amp,
                                      canonical_sha256=hashlib.sha256(can.tobytes()).hexdigest(),**meta))
                        if measured is not None:
                            require(all(np.isfinite(v) for v in measured.values()), 'NONFINITE_MEASURE')
                        measures.append(measured)
                    require(ac is None or bool(np.isfinite(ac).all()), 'NONFINITE_CONTROLS')
                    records.append(dict(anchor=a,controls=ac,measures=measures))
                complete=all(a['anchor']['valid'] and all(v is not None and v['energy']>p['energy_min'] for v in a['measures']) for a in records)
                np.savez_compressed(target/(key(image)+'.npz'),raw=np.stack(raws),keep=keep)
                save(target/(key(image)+'.json'),dict(**row,clean_score=score,sham_error=error,complete=complete,anchors=records,edits=edits))
                print(json.dumps(dict(image=image,complete=complete,forwards=ledger.count,seconds=time.monotonic()-start)),flush=True)
            del bank
        require(ledger.count==p['forward_planned'],'Unexpected forward count')
        verify_seal(out)
        save(target/'artifacts.json',{f.name:sha(f) for f in sorted(target.iterdir()) if f.is_file()})
        save(target/'receipt.json',dict(artifacts_sha256=sha(target/'artifacts.json'),ledger_sha256=sha(out/'forward_ledger.jsonl'),status='ENGINEERING_PASS',forward_count=ledger.count,seconds=time.monotonic()-start,
             gpu_peak_bytes=torch.cuda.max_memory_allocated(),parity=parity,sham_max_error=sham_max,manifest_sha256=sha(out/'manifest.json')))
    except BaseException as e:
        save(target/'failure.json',dict(status='STOP_ENGINEERING',error=repr(e),charged_forwards=ledger.count,seconds=time.monotonic()-start))
        raise
    finally:
        signal.alarm(0); ledger.f.close()
    print(json.dumps(read(target/'receipt.json')),flush=True)


def analyze(args, p):
    import numpy as np
    from research.diagnostics.probe_transfer import CONTROL_COLUMNS,ridge_predict,cluster_interval,verdict
    require(not (args.output/'results.json').exists(),'No result overwrite')
    verify_seal(args.output)
    receipt=read(args.output/'inference/receipt.json')
    require(receipt['status']=='ENGINEERING_PASS','Engineering gate')
    require(sha(args.output/'inference/artifacts.json')==receipt['artifacts_sha256'], 'Artifact manifest changed')
    require(sha(args.output/'forward_ledger.jsonl')==receipt['ledger_sha256'], 'Ledger changed')
    for name,expected in read(args.output/'inference/artifacts.json').items():
        require(sha(args.output/'inference'/name)==expected, 'Inference artifact changed: '+name)
    m=read(args.output/'manifest.json')
    images=[read(args.output/'inference'/(key(s['image'])+'.json')) for s in m['samples']]
    support={c:{r:sum(s['complete'] and s['class_name']==c and s['role']==r for s in images) for r in ('fit','screen')} for c in p['classes']}
    if any(s['fit']<p['min_fit_complete'] or s['screen']<p['min_screen_complete'] for s in support.values()):
        save(args.output/'results.json',dict(status='INCONCLUSIVE_SUPPORT',support=support,replacement=p['replacement'])); return
    results=[]; predictions=[]; image_losses=[]; scales={}
    for cls in p['classes']:
        valid=[s for s in images if s['complete'] and s['class_name']==cls]
        normal_roi=[a['controls'][0] for s in valid if s['role']=='fit' for a in s['anchors']]
        scale=float(np.subtract(*np.quantile(normal_roi,[.75,.25]))); scales[cls]=scale
        require(np.isfinite(scale), 'NONFINITE_SCALE')
        if scale<=p['iqr_min']:
            save(args.output/'results.json',dict(status='INCONCLUSIVE_TARGET_SCALE',support=support,scales=scales,replacement=p['replacement'])); return
        def rows(role,family):
            out=[]
            for s in valid:
                if s['role']!=role: continue
                shift=1+int(hashlib.sha256((p['selection_salt']+'|shuffle|'+s['image']).encode()).hexdigest()[:8],16)%3
                for i,a in enumerate(s['anchors']):
                    probe=[v['delta']/scale for v in a['measures'][:4]]
                    shuffled=[v['delta']/scale for v in s['anchors'][(i+shift)%4]['measures'][:4]]
                    for k in range(2):
                        j=4+2*family+k; q=a['measures'][j]
                        controls=a['controls']+[v['energy'] for v in a['measures'][:4]]+[p['challenges'][j-4][1],q['energy'],q['changed_fraction'],q['clipped_fraction']]
                        out.append(dict(image=s['image'],anchor=i,strength=p['challenges'][j-4][1],x=controls,probe=probe,shuffle=shuffled,y=q['delta']/scale))
            return out
        for trainfamily in (0,1):
            fit=rows('fit',trainfamily); test=rows('screen',1-trainfamily)
            ys=np.array([r['y'] for r in fit]); yt=np.array([r['y'] for r in test])
            losses={}
            for arm,extra in [('simple',None),('probe','probe'),('shuffle','shuffle')]:
                x=[r['x']+(r[extra] if extra else []) for r in fit]; z=[r['x']+(r[extra] if extra else []) for r in test]
                yh=ridge_predict(x,ys,z,p['ridge_lambda_mean_loss']); losses[arm]=np.abs(yh-yt)
                for r,yhat in zip(test,yh):
                    predictions.append(dict(class_name=cls,train_operator=['shift','flip'][trainfamily],test_operator=['flip','shift'][trainfamily],
                         image=r['image'],anchor=r['anchor'],strength=r['strength'],arm=arm,target=r['y'],prediction=float(yhat),scale=scale))
            results.append(dict(class_name=cls,train_operator=['shift','flip'][trainfamily],test_operator=['flip','shift'][trainfamily],
                         n_fit_images=support[cls]['fit'],n_screen_images=support[cls]['screen'],scale=scale,
                         mae={a:float(v.mean()) for a,v in losses.items()},raw_mae={a:float(v.mean()*scale) for a,v in losses.items()},
                         target_range=[float(yt.min()),float(yt.max())],target_std=float(yt.std())))
            for image in sorted({r['image'] for r in test}):
                ix=[i for i,r in enumerate(test) if r['image']==image]
                image_losses.append(dict(class_name=cls,image=image,direction=trainfamily,**{a:float(v[ix].mean()) for a,v in losses.items()}))
    grouped=[]
    for cls in p['classes']:
        for image in sorted({r['image'] for r in image_losses if r['class_name']==cls}):
            rr=[r for r in image_losses if r['image']==image]
            require(len(rr)==2,'Both directions required for each cluster')
            grouped.append(dict(class_name=cls,image=image,**{a:float(np.mean([r[a] for r in rr])) for a in ('simple','probe','shuffle')}))
    contrasts={}
    for name,left,right in [('primary','simple','probe'),('local_specificity','shuffle','probe')]:
        vals=[[r[left]-r[right] for r in grouped if r['class_name']==c] for c in p['classes']]
        contrasts[name]=dict(delta=float(np.mean([np.mean(v) for v in vals])),ci95=cluster_interval(vals,p['bootstrap_seed'],p['bootstrap_replicates']))
    macro={a:float(np.mean([r['mae'][a] for r in results])) for a in ('simple','probe','shuffle')}
    save(args.output/'predictions.json',predictions)
    save(args.output/'image_losses.json',grouped)
    save(args.output/'results.json',dict(status=verdict(contrasts['primary']['ci95']),support=support,scales=scales,contrasts=contrasts,
         macro_mae=macro,relative_mae_improvement=contrasts['primary']['delta']/macro['simple'] if macro['simple']>0 else None,per_class_direction=results,
         control_columns=CONTROL_COLUMNS,replacement=p['replacement'],scope=p['scope'],
         ci_scope='Stratified source-image bootstrap conditional on fixed fit, bank and classes; no refitting uncertainty.'))
    print(json.dumps(read(args.output/'results.json')),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['prepare','infer','analyze'])
    ap.add_argument('--data',type=Path,required=True); ap.add_argument('--assets',type=Path,required=True); ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args(); globals()[args.stage](args,read(P/'protocol.json'))
