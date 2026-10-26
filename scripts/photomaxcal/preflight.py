"""CPU-only PhotoMaxCal-v1 identity, split, and budget preflight."""
import argparse, gzip, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ('candle','capsules','cashew','chewinggum','fryum','pipe_fryum')
SEEDS = (17,29,43)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text())

def main(out):
    p=read(ROOT/'research/outputs/course_p3_af_v1/execution_protocol.json')
    scores_path=ROOT/'research/outputs/course_p3_af_v1/scores.json.gz'
    score_rows=json.load(gzip.open(scores_path,'rt'))
    params_path=ROOT/'research/outputs/course_p3_crossmodel_v1/parameters/primary.json'
    thresholds_path=ROOT/'research/outputs/course_p3_af_v1/thresholds.json'
    split_path=ROOT/'research/outputs/p3_design_20261022/normal_split_design.json'
    inventory_path=ROOT/'research/outputs/course_p3_af_v1/input_inventory.json.gz'
    bank_manifest_path=ROOT/'research/outputs/course_p3_af_v1/bank_selection_manifest.json.gz'
    params=read(params_path); old_thresholds=read(thresholds_path)
    split=read(split_path)['classes']
    inventory=json.load(gzip.open(inventory_path,'rt'))
    bank_manifest=json.load(gzip.open(bank_manifest_path,'rt'))
    assert p['normal_threshold']==50 and p['threshold_rank']==49 and p['strict_threshold'] is True
    assert set(p['classes'])==set(CLASSES)
    counts={}; fit_ids={}; threshold_ids={}; test_ids={}; content_sha={}; reference_ids={}
    for cls in CLASSES:
        # The original execution protocol repeats the same frozen split by configuration.
        b=p['normal_groups'][cls]
        assert split[cls]['normal_fit']==b['normal_fit']
        assert split[cls]['normal_threshold']==b['normal_threshold']
        threshold_ids[cls]=set(b['normal_threshold'])
        fit_ids[cls]=set(b['normal_fit'])
        test_ids[cls]={r['image'] for r in score_rows if r['class_name']==cls and r['role']=='test'}
        assert len(threshold_ids[cls])==50 and len(fit_ids[cls])==50
        assert not threshold_ids[cls]&fit_ids[cls]
        assert not threshold_ids[cls]&test_ids[cls]
        assert not fit_ids[cls]&test_ids[cls]
        refs=set()
        for seed in SEEDS:
            got=next(r['references'] for r in bank_manifest if r['class_name']==cls and r['seed']==seed)
            expected=read(ROOT/'research/outputs/course_p1p2/manifest.json')['classes'][cls]['references'][str(seed)]['4']
            assert got==expected,(cls,seed,'bank reference identity mismatch')
            refs.update(got)
        reference_ids[cls]=refs
        assert not refs&fit_ids[cls] and not refs&threshold_ids[cls] and not refs&test_ids[cls]
        for image in threshold_ids[cls]|refs:
            relative='data/visa_course/raw/'+image
            assert relative in inventory,('missing raw image identity',relative)
            content_sha[image]=inventory[relative]
        assert len(test_ids[cls])>=100
        for seed in SEEDS:
            assert set(params[f'ad_common448_k4_s{seed}'][cls]['normal_threshold'])==threshold_ids[cls]
            # Legacy clean-only image threshold is frozen separately and must remain untouched.
            assert 'E_mean' in old_thresholds[cls][str(seed)]
        counts[cls]={'fit':len(fit_ids[cls]),'threshold':len(threshold_ids[cls]),'test_images':len(test_ids[cls])}
    # Validate that all old score records have unique role/config/image/condition identities,
    # and that the fixed test matrix has the expected four conditions without evaluating labels.
    keys=[(r['class_name'],r['seed'],r['image'],r['condition']) for r in score_rows]
    assert len(keys)==len(set(keys))
    condition_set={'clean','dim_070','bright_130','shift_12_m8'}
    test_records=[r for r in score_rows if r['role']=='test']
    assert {r['condition'] for r in test_records}==condition_set
    for cls in CLASSES:
        for seed in SEEDS:
            block=[r for r in test_records if r['class_name']==cls and r['seed']==seed]
            per_condition={c:sum(r['condition']==c for r in block) for c in condition_set}
            assert len(set(per_condition.values()))==1 and next(iter(per_condition.values()))>0
    assert all('E_mean' in r['scores'] for r in score_rows if r['role']=='calibration' and r['condition']=='clean')
    clean_threshold_scores=[dict(class_name=r['class_name'],seed=r['seed'],image=r['image'],
        condition='clean',role='normal_threshold',E_mean=float(r['scores']['E_mean']))
        for r in score_rows if r['role']=='calibration' and r['condition']=='clean'
        and r['image'] in threshold_ids[r['class_name']]]
    assert len(clean_threshold_scores)==900
    clean_path=out.parent/'normal_threshold_clean_scores.json'
    clean_path.parent.mkdir(parents=True,exist_ok=True)
    clean_path.write_text(json.dumps(clean_threshold_scores,separators=(',',':'),allow_nan=False)+'\n')
    inputs=[ROOT/'research/outputs/course_p3_af_v1/execution_protocol.json',scores_path,
            thresholds_path,params_path,split_path,inventory_path,bank_manifest_path,
            ROOT/'research/outputs/course_p1p2/manifest.json',ROOT/'research/course/p3_af.py',ROOT/'research/course/models.py',
            ROOT/'research/outputs/course_p3_af_v1/score_receipt.json',
            ROOT/'research/outputs/course_p3_crossmodel_v1/score_receipt.json']
    receipt={'status':'PASS_CPU_IDENTITIES_AND_SPLITS_ONLY','class_seed_configs':18,
      'normal_threshold_ids':300,'normal_fit_ids':300,
      'unique_test_images_by_class':{k:v['test_images'] for k,v in counts.items()},
      'test_score_records':len(test_records),'test_outcomes_read':False,
      'forward_budget':{'DINO':1194,'AC':618,'wall_seconds':3600,'allocator_fraction':0.20,'cpu_threads':2},
      'counts_by_class':counts,'input_sha256':{str(x.relative_to(ROOT)):sha(x) for x in inputs},
      'source_image_sha256':content_sha,
      'reference_ids_by_class':{k:sorted(v) for k,v in reference_ids.items()},
      'normal_threshold_clean_scores_count':len(clean_threshold_scores),
      'normal_threshold_clean_scores_sha256':sha(clean_path),
      'preflight_code_sha256':sha(Path(__file__)),
      'scope':'identity, disjointness, frozen split, and budget check; no score aggregation or GT access'}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--output',type=Path,default=ROOT/'research/outputs/photomaxcal_v1/preflight.json')
    main(a.parse_args().output)
