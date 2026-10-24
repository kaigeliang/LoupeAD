"""Synthetic CPU checks; never reads real dataset labels or runs a model."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from research.course.mvtec_ad_baselines.common import ROOT, save, read, sha, key, config_id
from scripts.mvtec_ad import evaluate as ev



def expect_error(fn, text):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError(text)


def run():
    # A real old entry point is imported, then both evaluators receive the same
    # synthetic byte inputs and metric kernels in separate temporary run trees.
    spec = importlib.util.spec_from_file_location('legacy_eval_fixture', ROOT/'scripts/course/evaluate.py')
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    checks = {}
    with tempfile.TemporaryDirectory(prefix='mvtec_ad-eval-selfcheck-') as tmp:
        root = Path(tmp)
        for name in ['scripts/mvtec_ad/evaluate.py',
                     'research/course/mvtec_ad_baselines/common.py', 'research/course/metrics.py',
                     'research/course/operating.py', 'research/course/p1_operating_mask_protocol.json']:
            target = root/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/name, target)
        p = {'shots':[1], 'seeds':[17,29,43], 'target_fpr':.05}
        classes = ['bottle','toothbrush']
        cid = 'template_common448'
        data, run, out = root/'data', root/'runs/new', root/'outputs'
        data.mkdir(); run.mkdir(parents=True)
        protocol_path, manifest_path = root/'protocol.json', root/'manifest.json'
        save(protocol_path, p)
        mask = np.zeros((32,48), np.uint8)
        mask[3:8,4:10] = 255
        mask[27,40] = 255
        Image.fromarray(mask).save(data/'mask.png')
        g = np.asarray(Image.fromarray(mask).resize((448,448), Image.Resampling.NEAREST)) > 0
        samples = []
        for cls in classes:
            for i in range(20):
                samples.append(dict(class_name=cls, image=f'{cls}/cal{i}.png', role='calibration', label=0, mask=None))
            for i in range(4):
                samples.append(dict(class_name=cls, image=f'{cls}/test{i}.png', role='test', label=int(i>=2),
                                    mask='mask.png' if i>=2 else None,
                                    mask_audit={'sha256':sha(data/'mask.png')} if i>=2 else None))
        m = dict(classes={c:{} for c in classes}, samples=samples)
        save(manifest_path, m)
        save(run/'run_identity.json', {'identity_sha256':'synthetic-only-no-model'})
        for sample in samples:
            index = int(sample['image'].split('/')[-1].split('.')[0].replace('cal','').replace('test',''))
            if sample['role']=='calibration':
                a = np.full((448,448), index/1000, np.float32); score=index/1000
            else:
                a = np.full((448,448), .02+index*.01, np.float32)
                if index>=2:
                    a[g] = .5 if index==2 else .08
                score = [.095, .2, .7, .08][index]
            path = run/'predictions'/cid/sample['class_name']/f'{key(sample["image"])}.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, map=a)
            save(path.with_suffix('.json'), dict(image=sample['image'], role=sample['role'],
                class_name=sample['class_name'], configuration=cid, score=score, timing={}, extra={},
                map_sha256=sha(path), protocol_sha256=sha(protocol_path), manifest_sha256=sha(manifest_path),
                identity_sha256='synthetic-only-no-model'))
        oldrun = root/'runs/legacy'
        shutil.copytree(run, oldrun)
        for module, which_run in [(ev,run),(legacy,oldrun)]:
            module.ROOT=root; module.RUN=which_run; module.DATA=data
            module.PROTOCOL=protocol_path; module.MANIFEST=manifest_path
            module.OUT=out; module.protocol=lambda: (p,m)
            module.configurations=lambda _: [cid]
        ev.__file__=str(root/'scripts/mvtec_ad/evaluate.py')
        legacy.progress=lambda *args,**kwargs: None
        with contextlib.redirect_stdout(io.StringIO()):
            legacy.evaluate()
            ev.evaluate()
        for cls in classes:
            oldrow=read(oldrun/'metrics'/cid/f'{cls}.json')
            newrow=read(run/'metrics'/cid/f'{cls}.json')
            for field in ['metrics','predictions','components','original_components']:
                if field == 'metrics':
                    oldrow[field].pop('threshold_calibration_track',None)
                    newrow[field].pop('threshold_calibration_track',None)
                if oldrow[field] != newrow[field]:
                    raise AssertionError(f'Legacy numerical parity failed: {cls}/{field}')
        checks['legacy_metric_prediction_and_component_exact_parity']='PASS: two synthetic classes, 20 normals each'
        with contextlib.redirect_stdout(io.StringIO()):
            rows=ev.evaluate()
        assert all(r['status']=='VERIFIED_CACHE' for r in rows)
        checks['signed_cache_reuse']='PASS'
        sample=samples[0]
        path=ev.map_path(cid,sample)
        original_bytes=path.read_bytes()
        path.write_bytes(original_bytes+b'corruption')
        expect_error(lambda:ev.evaluate_class(p,m,cid,classes[0]), 'tampered map accepted')
        path.write_bytes(original_bytes)
        meta_path=path.with_suffix('.json'); original_meta=read(meta_path)
        save(meta_path,dict(original_meta,identity_sha256='different-run'))
        expect_error(lambda:ev.load_map(cid,sample,True), 'wrong run accepted')
        save(meta_path,original_meta)
        with np.load(path) as z: amap=z['map'].copy()
        np.savez_compressed(path,map=amap[:2,:2])
        save(meta_path,dict(original_meta,map_sha256=sha(path)))
        expect_error(lambda:ev.load_map(cid,sample,True), 'wrong shape accepted')
        path.write_bytes(original_bytes);save(meta_path,original_meta)
        checks['tampered_map_run_identity_and_shape_rejected']='PASS'
        wrong=copy.deepcopy(m);wrong['samples']=[s for s in wrong['samples'] if s!=samples[0]]
        expect_error(lambda:ev.evaluate_class(p,wrong,cid,classes[0]),'19 calibration normals accepted')
        checks['calibration_budget_guard']='PASS'
        summary={config_id('ad','common448',1,seed):{n:v for n in ev.METRICS}
                 for seed,v in zip(p['seeds'],[.2,.4,.6])}
        rows=ev.mean_std_rows(summary,'synthetic',p)
        assert len(rows)==1
        assert abs(rows[0]['image_auroc_mean']-.4)<1e-12
        assert abs(rows[0]['image_auroc_std']-.2)<1e-12
        checks['three_seed_sample_std_ddof1']='PASS'
        example=read(run/'metrics'/cid/f'{classes[0]}.json')['metrics']
        partial={cid:{c:example for c in classes[:-1]}}
        assert ev.cohort_summary(partial,classes,p)=={}
        checks['partial_cohort_macro_suppressed']='PASS'
    return dict(schema='mvtec_ad-evaluation-selfcheck-v1',status='PASS',
                scope='synthetic CPU numerical parity and provenance guards only; no real-model evaluation',
                source_sha256={str(path.relative_to(ROOT)):sha(path) for path in
                    [ROOT/'scripts/mvtec_ad/evaluate.py',
                     ROOT/'scripts/mvtec_ad/selfcheck_evaluation.py',ROOT/'scripts/course/evaluate.py',
                     ROOT/'research/course/metrics.py']},checks=checks)


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2))
