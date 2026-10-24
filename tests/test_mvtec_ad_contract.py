"""Synthetic CPU contracts; no target payload, model forward or GPU command."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.course.mvtec_ad_baselines import common as c
from scripts.mvtec_ad import run_pipeline as pipeline


@pytest.fixture
def contract(tmp_path, monkeypatch):
    for name in ('research/course/protocol.json', 'research/course/source_snapshots.json'):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, path)
    p = c.read(tmp_path/'research/course/protocol.json')
    p.update(classes=list(c.CLASSES), execution_classes=list(c.CLASSES),
        normal_calibration_per_class=20, normal_validation_per_class=10,
        expected_class_configurations=435, expected_prediction_records=9570,
        weights=dict(c.EXPECTED_WEIGHTS), baseline_protocol_sha256=c.BASELINE_PROTOCOL_SHA,
        accepted_review='research/course/mvtec_ad_v1/review_receipt.json',
        resources=dict(gpu_uuid='GPU-synthetic', allow_shared_gpu=True,
            max_model_wall_seconds=14400, max_gpu_allocated_bytes=6*1024**3,
            minimum_free_disk_gib=.001, minimum_runtime_free_disk_gib=20))
    p['ac'].update(auxiliary_training_dataset='VisA', target_dataset='MVTec AD')
    p['ad']['masking_by_class'] = dict(c.AD_MASKING)
    data_protocol=tmp_path/'research/course/mvtec_ad_v1/protocol.json'
    c.save(data_protocol,dict(scope='synthetic test data partition'))
    p.update(accepted_data_manifest='research/course/mvtec_ad_v1/manifest.json',data_protocol_sha256=c.sha(data_protocol))
    m = dict(classes={}, samples=[], audit_status='PASS', fixture_only=False,protocol_sha256=c.sha(data_protocol))
    for cls in c.CLASSES:
        spec = dict(train=[], validation=[], calibration=[], test=[], references={})
        for i in range(62):
            role = 'calibration' if i < 20 else 'validation' if i < 30 else 'train' if i < 60 else 'test'
            anomalous = i == 61
            folder = 'test/crack' if anomalous else 'test/good' if role=='test' else 'train/good'
            image = f'{cls}/{folder}/{i:03}.png'
            payload = image.encode()
            mask = f'{cls}/ground_truth/crack/{i:03}_mask.png' if anomalous else None
            m['samples'].append(dict(image=image, class_name=cls, role=role, label=int(anomalous), mask=mask,
                image_audit=dict(sha256=hashlib.sha256(payload).hexdigest()),
                mask_audit=dict(sha256='a'*64) if anomalous else None))
            spec[role].append(image)
            if role != 'test':
                path=tmp_path/'data'/image;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
        for offset, seed in enumerate(p['seeds']):
            full=spec['train'][offset:offset+8]
            spec['references'][str(seed)]={str(k):full[:k] for k in p['shots']}
        m['classes'][cls]=spec
    for name,value in dict(ROOT=tmp_path, DATA=tmp_path/'data', RUN=tmp_path/'runs/test',
            OUT=tmp_path/'out', PROTOCOL=tmp_path/'protocol.json',
            MANIFEST=tmp_path/'manifest.json', REVIEW=tmp_path/'review.json').items():
        monkeypatch.setattr(c,name,value)
    c.save(c.MANIFEST,m)
    c.save(c.REVIEW,dict(verification_status='VERIFIED',manifest_sha256=c.sha(c.MANIFEST)))
    p.update(accepted_data_manifest_sha256=c.sha(c.MANIFEST),accepted_review_sha256=c.sha(c.REVIEW))
    c.save(c.PROTOCOL,p)
    return p,m


def test_contract_counts_and_smallest_class_fit(contract):
    p,m=contract
    c.protocol()
    assert len(m['classes']['toothbrush']['train'])==30
    assert c.expected_counts(p,m)==dict(class_configurations=435,prediction_records=9570,
        query_images=330,calibration_images=300,test_images=30)
    # Full classic metadata count, without reading/creating any test image.
    expanded=copy.deepcopy(m)
    expanded['samples'] += [dict(m['samples'][-1]) for _ in range(1725-30)]
    assert c.expected_counts(p,expanded)['prediction_records']==58725


@pytest.mark.parametrize('change', [
    lambda p,m: m.update(fixture_only=True),
    lambda p,m: m.update(audit_status='FIXTURE_ONLY'),
    lambda p,m: p.update(normal_calibration_per_class=50),
    lambda p,m: p.update(expected_prediction_records=9571),
    lambda p,m: p['ac'].update(auxiliary_training_dataset='MVTec AD'),
    lambda p,m: p['weights'].__setitem__(c.AC_PROMPT,'0'*64),
    lambda p,m: p['ad']['masking_by_class'].__setitem__('bottle',True),
    lambda p,m: p['ad'].__setitem__('mask_pca_threshold',11),
    lambda p,m: m['classes']['toothbrush']['references']['29'].__setitem__('8',m['classes']['toothbrush']['references']['17']['8']),
    lambda p,m: m['classes']['toothbrush']['references']['17'].__setitem__('1',m['classes']['toothbrush']['calibration'][:1]),
    lambda p,m: m['samples'][0].__setitem__('image','../escape.png'),
    lambda p,m: m['samples'][0].__setitem__('label',1),
    lambda p,m: m['classes']['toothbrush']['validation'].append(m['classes']['toothbrush']['train'][0]),
])
def test_contract_rejects_invalid_scope_or_budget(contract,change):
    p,m=contract;change(p,m)
    with pytest.raises((ValueError,KeyError)):c.validate_contract(p,m)


def test_review_and_manifest_exact_byte_binding(contract):
    c.protocol()
    c.MANIFEST.write_bytes(c.MANIFEST.read_bytes()+b' ')
    with pytest.raises(ValueError,match='manifest changed'):c.protocol()


def test_preflight_reads_only_normals_and_does_not_write_run(contract,monkeypatch):
    # Test images and masks intentionally do not exist. No GPU/runtime import needed.
    monkeypatch.setattr(c,'identity',lambda:dict(identity_sha256='synthetic-source-weights-qualified'))
    result=c.preflight()
    assert result['status']=='PASS_CPU_PREFLIGHT'
    assert result['normal_image_hashes_verified']==900
    assert result['test_images_read']==result['gt_masks_read']==result['new_model_forwards']==0
    assert not c.RUN.exists() and not c.OUT.exists()
    sample=contract[1]['samples'][0]
    (c.DATA/sample['image']).write_bytes(b'changed')
    assert c.preflight()['status']=='NOT_READY'


def test_preflight_missing_assets_returns_failure_exit_without_model_import(tmp_path):
    # Empty independent clone of entrypoints: even torch is blocked at import.
    for name in ('scripts/mvtec_ad/run_baselines.py','scripts/mvtec_ad/run_pipeline.py',
                 'research/course/mvtec_ad_baselines/common.py'):
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)
    guard=tmp_path/'sitecustomize.py'
    guard.write_text("import builtins\no=builtins.__import__\ndef guarded(n,*a,**k):\n if n.split('.')[0] in ('torch','cv2','numpy'): raise RuntimeError('model import attempted')\n return o(n,*a,**k)\nbuiltins.__import__=guarded\n")
    import os
    for script in ('run_baselines.py','run_pipeline.py'):
        result=subprocess.run([sys.executable,str(tmp_path/'scripts/mvtec_ad'/script),'--preflight'],
            cwd=tmp_path,env=dict(os.environ,PYTHONPATH=str(tmp_path),PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True)
        assert result.returncode==2,result.stderr
        assert json.loads(result.stdout)['status']=='NOT_READY'
    assert not (tmp_path/'runs').exists()


def test_pipeline_contains_no_old_reuse_or_data_fetch_and_four_normal_gates():
    commands=pipeline.commands('python')
    assert len(commands)==12 and sum('normal_parity' in name for name,_,_ in commands)==4
    text=json.dumps(commands)
    assert all(x not in text for x in ('visa12','reuse','prepare_dataset','download'))
    assert commands[-1][1][-1]=='--summarize'


def test_runtime_disk_floor(monkeypatch):
    monkeypatch.setattr(pipeline.shutil,'disk_usage',lambda _: type('Disk',(),{'free':19*1024**3})())
    assert not pipeline.disk_snapshot({'minimum_runtime_free_disk_gib':20})['sufficient']


def test_score_freeze_requires_exact_matrix_and_hash(tmp_path,monkeypatch):
    run=tmp_path/'run';out=tmp_path/'out';protocol=tmp_path/'protocol';manifest=tmp_path/'manifest'
    protocol.write_text('p');manifest.write_text('m')
    for name,value in dict(RUN=run,OUT=out,PROTOCOL=protocol,MANIFEST=manifest).items():monkeypatch.setattr(pipeline,name,value)
    monkeypatch.setattr(pipeline,'configurations',lambda p:['fixture'])
    c.save(run/'run_identity.json',dict(identity_sha256='synthetic'))
    sample=dict(image='toothbrush/train/good/001.png',class_name='toothbrush',role='calibration')
    m=dict(samples=[sample],classes={'toothbrush':{}});p=dict(shots=[1],seeds=[17])
    with pytest.raises(ValueError,match='not complete'):pipeline.freeze_scores(p,m,'source')
    path=run/'predictions/fixture/toothbrush'/f'{c.key(sample["image"])}.json'
    path.parent.mkdir(parents=True);array=path.with_suffix('.npz');array.write_bytes(b'synthetic-not-decoded')
    c.save(path,dict(sample,configuration='fixture',identity_sha256='synthetic',
        protocol_sha256=c.sha(protocol),manifest_sha256=c.sha(manifest),map_sha256=c.sha(array)))
    assert pipeline.freeze_scores(p,m,'source')['status']=='ALL_SCORES_EXPORTED'
    with pytest.raises(ValueError,match='wall limit'):pipeline.freeze_scores(p,m,'source',deadline=0)
    array.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):pipeline.freeze_scores(p,m,'source')


def test_rank20_strict_threshold_and_ties():
    from research.course.metrics import threshold,image_metrics
    assert threshold(list(range(20)))==19
    got=image_metrics([0,0,1,1],[19,20,19,20],list(range(20)))
    assert got['false_positive_images']==got['true_positive_images']==1
    assert threshold([1]*20)==1
    with pytest.raises(ValueError,match='Insufficient'):threshold(list(range(18)))
    assert threshold(list(range(19)))==18


def test_full_435_aggregation_and_partial_refusal(contract,tmp_path,monkeypatch):
    import csv
    from scripts.mvtec_ad import evaluate as ev
    p,m=contract
    for name in ('ROOT','RUN','OUT','PROTOCOL','MANIFEST'):monkeypatch.setattr(ev,name,getattr(c,name))
    monkeypatch.setattr(ev,'protocol',lambda:(p,m))
    monkeypatch.setattr(ev,'code_signature',lambda:{'synthetic':'code-hash'})
    c.save(c.RUN/'run_identity.json',dict(identity_sha256='synthetic'))
    metrics={cid:{cls:dict({name:.5 for name in ev.METRICS},threshold=.3,map_threshold=.4,
        normal_images=1,anomaly_images=1,calibration_normals=20,approximation_status='PASS')
        for cls in c.CLASSES} for cid in c.configurations(p)}
    monkeypatch.setattr(ev,'read_new_rows',lambda p,m:(metrics,[],{'synthetic':'rowhash'}))
    receipt=ev.summarize_complete()
    assert receipt['evaluated_class_configurations']==435 and receipt['complete_macro_configurations']==29
    for name,count in [('per_class_all_configurations.csv',435),('ad_per_class_mean_std.csv',120),('macro_mean_std.csv',13)]:
        with (c.OUT/'tables'/name).open() as f:assert len(list(csv.DictReader(f)))==count
    monkeypatch.setattr(ev,'read_new_rows',lambda p,m:(metrics,[['ae_common448','bottle']],{}))
    with pytest.raises(ValueError,match='435'):ev.summarize_complete()
