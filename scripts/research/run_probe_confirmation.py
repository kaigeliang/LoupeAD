"""Prospective new-source check under the remaining 600 encoder-forward budget."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research.course.common import read,save,sha,key
from scripts.research.run_probe_transfer import ForwardLedger,require
P=ROOT/'research/outputs/probe_confirmation_v1'


def source_files():
    return ['research/outputs/probe_confirmation_v1/protocol.json','research/outputs/probe_confirmation_v1/protocol.md',
            'research/diagnostics/probe_confirmation.py','scripts/research/run_probe_confirmation.py',
            'research/diagnostics/probe_transfer.py','research/diagnostics/probe_refit.py','scripts/research/run_probe_transfer.py',
            'scripts/research/run_backbone_real_defects.py','research/course/common.py','research/course/models.py',
            'research/course/source_snapshots.json','research/outputs/course_p1p2/manifest.json','research/outputs/course_p1p2/metrics_by_class.json']


def verify_prior(args,p):
    require(sha(args.prior/'manifest.json')==p['prior_manifest_sha256'],'Prior manifest changed')
    require(sha(args.prior/'inference/artifacts.json')==p['prior_artifacts_sha256'],'Prior artifacts changed')
    require(sha(args.prior/'forward_ledger.jsonl')==p['prior_ledger_sha256'],'Prior budget ledger changed')
    n=len((args.prior/'forward_ledger.jsonl').read_text().splitlines())
    require(n==p['prior_forwards']==3400,'Prior charged count mismatch')
    require(sha(args.refit/'fits.json')==p['refit_fits_sha256'],'Readout source changed')
    return n


def prepare(args,p):
    import numpy as np
    from PIL import Image
    from research.diagnostics.probe_transfer import canonical
    require(not args.output.exists(),'Fresh output required')
    verify_prior(args,p)
    old=read(args.prior/'manifest.json');historical=read(args.prior/'inference/artifacts.json')
    source=ROOT/'research/outputs/course_p1p2/manifest.json'
    require(sha(source)==p['course_manifest_sha256'],'Course manifest changed')
    course=read(source)
    excluded={r['image']:r for r in old['exclusions']+old['samples']+[r for v in old['parities'].values() for r in v]}
    for v in old['references'].values():
        for r in v:excluded[r['image']]=r
    cache={}
    def identify(image):
        if image not in cache:
            with Image.open(args.data/image) as im:rgb=np.asarray(im.convert('RGB')).copy()
            cache[image]=dict(image=image,sha256=sha(args.data/image),rgb_sha256=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest(),
                canonical_sha256=hashlib.sha256(canonical(rgb).tobytes()).hexdigest(),native_wh=[rgb.shape[1],rgb.shape[0]])
        return dict(cache[image])
    blocked=[]
    for image,previous in sorted(excluded.items()):
        current=identify(image)
        require(current['sha256']==previous['sha256'] and current['rgb_sha256']==previous['rgb_sha256'],'Historical input changed')
        blocked.append(current)
    bytes_seen={r['sha256'] for r in blocked};rgb_seen={r['rgb_sha256'] for r in blocked};canonical_seen={r['canonical_sha256'] for r in blocked}
    candidates=sorted([s for s in course['samples'] if s['class_name']=='capsules' and s['role']=='train' and s['label']==0 and s['image'] not in excluded],key=lambda r:hashlib.sha256((p['selection_salt']+'|'+r['image']).encode()).hexdigest())
    selected=[];skipped=[]
    for s in candidates:
        row=identify(s['image'])
        if row['sha256'] in bytes_seen or row['rgb_sha256'] in rgb_seen or row['canonical_sha256'] in canonical_seen:
            skipped.append(row['image']);continue
        bytes_seen.add(row['sha256']);rgb_seen.add(row['rgb_sha256']);canonical_seen.add(row['canonical_sha256'])
        selected.append(dict(**row,class_name='capsules',role='prospective_evaluation',original_role='train'))
        if len(selected)==p['sources']:break
    require(len(selected)==16,'Insufficient eligible sources')
    refs=[identify(r['image']) for r in old['references']['capsules']]
    parity=[]
    for r in sorted([r for r in old['samples'] if r['class_name']=='capsules'],key=lambda r:r['image'])[:2]:
        rel=key(r['image'])+'.npz';require(sha(args.prior/'inference'/rel)==historical[rel],'Parity raw array changed')
        parity.append(dict(**identify(r['image']),raw_relative='inference/'+rel,raw_sha256=historical[rel]))
    models=[r for r in read(args.refit/'fits.json') if r['class_name']=='capsules' and r['recipe']=='dedup_nested']
    require(len(models)==72,'Wrong fixed model count')
    for row in models:
        require(set(row['fit_sources']).isdisjoint(s['image'] for s in selected),'Readout source overlap')
    save(args.output/'manifest.json',dict(samples=selected,references=refs,parities=parity,excluded=blocked,duplicate_skips=skipped,
         scope='Sources outside the preceding probe/refit pool; historical course exposure and acquisition-group independence unknown.'))
    save(args.output/'models.json',dict(refit_fits_sha256=p['refit_fits_sha256'],states=models))
    save(args.output/'preflight.json',dict(status='CPU_PREPARED',encoder_forwards=0,selected=16,excluded=len(blocked),decoded=len(cache),
         manifest_sha256=sha(args.output/'manifest.json'),models_sha256=sha(args.output/'models.json'),prior_forwards=3400,planned_new_forwards=578,planned_cumulative=3978))
    print(json.dumps(read(args.output/'preflight.json')),flush=True)


def verify_seal(output):
    seal=read(P/'freeze.json')
    for rel,expected in seal['sources'].items():require(sha(ROOT/rel)==expected,'Frozen source changed: '+rel)
    for name,expected in seal['prepared'].items():require(sha(output/name)==expected,'Frozen input/model changed: '+name)


def infer(args,p):
    import fcntl
    import numpy as np
    from PIL import Image
    out=args.output;lock=(out/'job.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(not (out/'inference').exists(),'No automatic replay')
    verify_seal(out);prior_count=verify_prior(args,p)
    m=read(out/'manifest.json')
    for r in m['samples']+m['references']+m['parities']:require(sha(args.data/r['image'])==r['sha256'],'Input bytes changed')
    for r in m['parities']:require(sha(args.prior/r['raw_relative'])==r['raw_sha256'],'Parity raw changed')
    weights=args.assets/'weights/dinov2_vits14_pretrain.pth';require(sha(weights)==p['weight_sha256'],'Weight identity')
    from scripts.research.run_backbone_real_defects import pinned_sources
    pinned=pinned_sources(args.assets)
    os.environ['XFORMERS_DISABLED']='1'
    import cv2
    import torch
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    from research.course.models import top_score
    from research.diagnostics.probe_transfer import canonical,anchors,edited,map_from_grid,describe,clean_controls
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    uuid=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    require(uuid==p['gpu_uuid'],'Unexpected GPU UUID')
    sys.path[:0]=[str(args.assets/'third_party'/n) for n in ('dinov2','AnomalyDINO')]
    from dinov2.hub.backbones import dinov2_vits14
    from src.backbones import DINOv2Wrapper
    from src.utils import rotate_image
    model=dinov2_vits14(pretrained=False);model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    model=model.eval().requires_grad_(False).cuda()
    target=out/'inference';target.mkdir()
    ledger=ForwardLedger(out/'forward_ledger.jsonl',min(p['new_forward_cap'],p['cumulative_cap']-prior_count))
    start=time.monotonic();signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(RuntimeError('WALL_CAP')));signal.alarm(p['wall_seconds'])
    save(target/'environment.json',dict(gpu_uuid=uuid,pid=os.getpid(),torch=torch.__version__,numpy=np.__version__,
         execution_commit=(ROOT/'RUN_COMMIT').read_text().strip(),third_party=pinned,weight_sha256=sha(weights),freeze_sha256=sha(P/'freeze.json'),timing='shared'))
    def rgb(image):
        with Image.open(args.data/image) as im:return np.asarray(im.convert('RGB')).copy()
    def feature(can,identity):
        x=TF.normalize(TF.to_tensor(can),[.485,.456,.406],[.229,.224,.225])[None].cuda()
        ledger.reserve(identity)
        with torch.inference_mode():f=model.get_intermediate_layers(x)[0][0]
        torch.cuda.synchronize();require(tuple(f.shape)==(1024,384) and bool(torch.isfinite(f).all()),'Bad encoder output')
        return f
    def grid(f,bank):
        q=F.normalize(f,dim=-1);values=[]
        for chunk in q.split(128):values.append((1-(chunk@bank.T).max(dim=1).values).clamp_min(0))
        result=torch.cat(values).cpu().numpy().reshape(32,32);require(bool(np.isfinite(result).all()),'NONFINITE_GRID');return result
    def mask(f):
        np.random.seed(0)
        return DINOv2Wrapper.compute_background_mask(None,f.cpu().numpy(),(32,32),threshold=10,masking_type=True).reshape(32,32)
    thresholds=read(ROOT/'research/outputs/course_p1p2/metrics_by_class.json')['ad_common448_k4_s17']['capsules']
    parity=[];sham_max=0.
    try:
        bf=[]
        for r in m['references']:
            can=canonical(rgb(r['image']))
            for angle in p['rotations']:bf.append(feature(np.asarray(rotate_image(can,angle)) if angle else can,f'reference|{r["image"]}|{angle}'))
        bank=F.normalize(torch.cat(bf),dim=-1);del bf
        for r in m['parities']:
            f=feature(canonical(rgb(r['image'])),f'parity|{r["image"]}');raw=grid(f,bank);keep=mask(f)
            with np.load(args.prior/r['raw_relative']) as z:
                err=float(np.max(np.abs(raw-z['raw'][0])));equal=bool(np.array_equal(keep,z['keep']))
            require(err<=p['parity_tolerance'] and equal,'PARITY_FAILED')
            np.savez_compressed(target/('parity_'+key(r['image'])+'.npz'),raw=raw,keep=keep)
            parity.append(dict(image=r['image'],raw_max_error=err,keep_equal=equal))
        for r in m['samples']:
            image=r['image'];native=rgb(image);can=canonical(native)
            require(hashlib.sha256(can.tobytes()).hexdigest()==r['canonical_sha256'],'Canonical identity changed')
            f=feature(can,f'clean|{image}');raw=grid(f,bank);keep=mask(f);amap=map_from_grid(raw,keep);score=top_score(np.where(keep,raw,0))
            sham=grid(feature(can.copy(),f'sham|{image}'),bank);err=float(np.max(np.abs(raw-sham)));sham_max=max(sham_max,err)
            require(err<=p['sham_tolerance'],'SHAM_FAILED')
            grids=[raw,sham];records=[];edits=[]
            for a in anchors(keep):
                controls=clean_controls(can,amap,a,score,thresholds['threshold'],thresholds['map_threshold'],keep)
                require(controls is None or bool(np.isfinite(controls).all()),'NONFINITE_CONTROLS')
                measures=[]
                for family,amp in p['probes']+p['challenges']:
                    changed,meta=edited(native,a,family,amp,image);processed=canonical(changed)
                    eraw=grid(feature(processed,f'edit|{image}|{a["anchor"]}|{family}|{amp}'),bank)
                    measured=describe(can,processed,amap,map_from_grid(eraw,keep),a,meta['clipped_fraction'])
                    require(measured is None or all(np.isfinite(v) for v in measured.values()),'NONFINITE_MEASURE')
                    grids.append(eraw);measures.append(measured)
                    edits.append(dict(anchor=a['anchor'],family=family,amplitude=amp,canonical_sha256=hashlib.sha256(processed.tobytes()).hexdigest(),**meta))
                records.append(dict(anchor=a,controls=controls,measures=measures))
            complete=all(a['anchor']['valid'] and all(v is not None and v['energy']>p['energy_min'] for v in a['measures']) for a in records)
            np.savez_compressed(target/(key(image)+'.npz'),raw=np.stack(grids),keep=keep)
            save(target/(key(image)+'.json'),dict(**r,clean_score=score,sham_error=err,complete=complete,anchors=records,edits=edits))
            print(json.dumps(dict(image=image,complete=complete,new_forwards=ledger.count,cumulative=prior_count+ledger.count)),flush=True)
        require(ledger.count==p['planned_new_forwards']==578,'Unexpected new forward count')
        verify_seal(out);verify_prior(args,p)
        save(target/'artifacts.json',{f.name:sha(f) for f in sorted(target.iterdir()) if f.is_file()})
        require(time.monotonic()-start<=p['wall_seconds'],'WALL_CAP')
        save(target/'receipt.json',dict(status='ENGINEERING_PASS',new_forwards=ledger.count,prior_forwards=prior_count,cumulative_forwards=prior_count+ledger.count,
             seconds=time.monotonic()-start,gpu_peak_bytes=torch.cuda.max_memory_allocated(),parity=parity,sham_max=sham_max,
             artifacts_sha256=sha(target/'artifacts.json'),ledger_sha256=sha(out/'forward_ledger.jsonl'),manifest_sha256=sha(out/'manifest.json')))
    except BaseException as exc:
        save(target/'failure.json',dict(status='STOP_ENGINEERING',error=repr(exc),charged_new_forwards=ledger.count,cumulative_forwards=prior_count+ledger.count));raise
    finally:signal.alarm(0);ledger.f.close()
    print(json.dumps(read(target/'receipt.json')),flush=True)


def analyze(args,p):
    import numpy as np
    from research.diagnostics.probe_confirmation import predict_group,summarize
    out=args.output;require(not (out/'results.json').exists(),'No overwrite')
    verify_seal(out);verify_prior(args,p)
    receipt=read(out/'inference/receipt.json');require(receipt['status']=='ENGINEERING_PASS','Engineering gate')
    require(sha(out/'inference/artifacts.json')==receipt['artifacts_sha256'],'Artifact manifest changed')
    require(sha(out/'forward_ledger.jsonl')==receipt['ledger_sha256'],'New ledger changed')
    for name,expected in read(out/'inference/artifacts.json').items():require(sha(out/'inference'/name)==expected,'Inference changed')
    all_records=[read(out/'inference'/(key(r['image'])+'.json')) for r in read(out/'manifest.json')['samples']]
    records=[r for r in all_records if r['complete']];excluded=[r['image'] for r in all_records if not r['complete']]
    if len(records)<p['min_complete']:
        save(out/'results.json',dict(status='INCONCLUSIVE_SUPPORT',complete=len(records),excluded=excluded,replacement='NOT_ASSESSED'));return
    models=read(out/'models.json')['states'];pred,targets=predict_group(records,models,p['shuffle_salt'])
    try:result=summarize(pred,targets,[r['image'] for r in records],p['bootstrap_seed'],p['bootstrap_replicates'])
    except ValueError as e:
        save(out/'results.json',dict(status='INCONCLUSIVE_METRIC',reason=str(e),complete=len(records),replacement='NOT_ASSESSED'));return
    result.update(complete=len(records),excluded=excluded,new_fits=0,new_forwards=receipt['new_forwards'],cumulative_forwards=receipt['cumulative_forwards'])
    np.savez_compressed(out/'predictions.npz',predictions=pred,targets=targets)
    save(out/'results.json',result)
    save(out/'analysis_receipt.json',dict(status='ANALYSIS_COMPLETE',models_sha256=sha(out/'models.json'),freeze_sha256=sha(P/'freeze.json'),new_fits=0,
         results_sha256=sha(out/'results.json'),predictions_sha256=sha(out/'predictions.npz'),prediction_count=pred.size,source_count=len(records)))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','infer','analyze']);
    for name in ('data','assets','prior','refit','output'):ap.add_argument('--'+name,type=Path,required=True)
    args=ap.parse_args();globals()[args.stage](args,read(P/'protocol.json'))
