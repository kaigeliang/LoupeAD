"""Portable audit and presentation of completed new-six closeout evidence."""
from pathlib import Path
import json,csv,hashlib,statistics
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/outputs/course_p1p2_visa12_v1';C=OUT/'closeout'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    verification=read(C/'verification.json');oracle=read(C/'pixel_oracle_validation.json');gallery=read(C/'gallery/receipt.json')
    assert verification['status']==oracle['status']=='PASS'
    assert gallery['status']=='MODEL_VISUAL_REVIEW_COMPLETE' and len({r['image'] for r in gallery['cases']})==20
    for p in gallery['pages']:assert sha(C/'gallery'/p['path'])==p['sha256']
    allrows=[];sources={};maxerr=0
    for path in sorted((C/'efficiency_isolated').glob('benchmark_*.json')):
        d=read(path);assert d['status']=='COMPLETE';sources[str(path.relative_to(OUT))]=sha(path)
        assert d['runner_sha256']==sha(ROOT/'scripts/closeout/benchmark_isolated.py')
        assert d['model_module_sha256']==sha(ROOT/'research/course/visa12_baselines/models.py')
        for r in d['results']:
            assert all(r[k]['other_compute_process_count']==0 for k in ['resource_before','resource_after'])
            assert len(r['samples'])==8
            maxerr=max(maxerr,max(s['formal_score_abs_error'] for s in r['samples']))
        allrows+=d['results']
    assert len(sources)==7 and len(allrows)==78 and maxerr<2e-5
    records=[]
    for cid in sorted({r['configuration'] for r in allrows}):
        rr=[r for r in allrows if r['configuration']==cid];assert len(rr)==6
        samples=[s for r in rr for s in r['samples']]
        mean=lambda key:statistics.mean(s[key] for s in samples if s[key] is not None)*1000 if any(s[key] is not None for s in samples) else None
        records.append(dict(configuration=cid,classes=6,measured_images=len(samples),mean_e2e_ms=mean('e2e_seconds'),feature_or_reconstruction_ms=mean('feature_or_reconstruction_seconds'),scoring_and_map_ms=mean('scoring_and_map_seconds'),peak_allocated_mib=max(s['gpu_peak_bytes'] for s in samples)/2**20,bank_mib=statistics.mean(r['bank_bytes'] for r in rr)/2**20,bank_build_seconds=statistics.mean(r['bank_build_seconds'] for r in rr)))
    with (C/'efficiency_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    result=dict(status='BASELINE_CLOSEOUT_VERIFIED',new6_predictions=52258,nested_map_score_checks=32436,nested_max_violation=verification['max_monotonic_violation'],image_max_error=verification['image_metric_max_abs_error'],pixel_oracle_subsets=42,pixel_oracle_max_error=oracle['max_abs_error'],model_reviewed_cases=20,human_review=False,efficiency_class_configs=78,measured_images=624,warmup_images=156,benchmark_score_max_error=maxerr,efficiency_source_hashes=sources,efficiency_summary_sha256=sha(C/'efficiency_summary.csv'),verification_sha256=sha(C/'verification.json'),oracle_sha256=sha(C/'pixel_oracle_validation.json'),gallery_sha256=sha(C/'gallery/receipt.json'),limitations=['Fresh efficiency covers new6; old6 timings remain historical, not a fresh pooled12 benchmark','First efficiency run had concurrent project CPU audit and stale model-module hash metadata; retained but superseded by isolated pass','Independent numerical audit and model visual review do not substitute for human review','Old6 numerical reuse passed; historical per-file byte continuity UNKNOWN','No course submission, public release, or full12 P3 result implied'])
    (C/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
