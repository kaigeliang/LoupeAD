"""Collect compact raw execution evidence without copying images or weights."""
from pathlib import Path
import shutil,sys
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import RUN,PROTOCOL,MANIFEST,read,save,sha
OUT=ROOT/'research/outputs/course_p1p2'


def main():
    dest=OUT/'execution';dest.mkdir(exist_ok=True);sources=[]
    sources+=list(RUN.glob('*_complete.json'))+list(RUN.glob('*_parity.json'))+list(RUN.glob('execution_*.json'))
    sources+=[RUN/'pipeline.log']
    sources+=list((RUN/'ae').glob('*/training_complete.json'))+list((RUN/'ae').glob('*/learning_curve.json'))
    sources+=list((RUN/'banks').glob('*/*.json'))
    sources+=[p for p in [RUN/'base_auditor_source.py',RUN/'base_audit_input_snapshot.json'] if p.exists()]
    log_names=['rgb_common448','template_common448','ad_common448','ad_native_ad448','ac_common448','ac_native_ac518','ae_common448','evaluate','early_metrics','p1_stress','pixel_oracle','verification','reporting']
    sources+=[RUN/'logs'/f'{name}.log' for name in log_names if (RUN/'logs'/f'{name}.log').exists()]
    sources+=list((RUN/'logs').glob('benchmark_*.log'))
    for source in sources:
        target=dest/source.relative_to(RUN);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    save(dest/'receipt.json',dict(status='RAW_EXECUTION_RECEIPTS_COLLECTED',protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),files={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file() and p.name!='receipt.json'},timing_note='Stage elapsed times may include verified cached records after scoped recovery. Use isolated benchmark tables for latency, not the last resumed stage wall time. AE learning curves include actual epoch seconds and selected normal-only validation loss. Raw pipeline.log retains earlier setup/resume errors; final status must be checked separately.'))
    manifest=read(MANIFEST);material=read(ROOT/'data/visa_course/materialization.json');samples={s['image']:s for s in manifest['samples']};groups=defaultdict(list)
    assert material['manifest_sha256']==sha(MANIFEST)
    for row in material['files']:
        if row['path'] in samples:groups[row['sha256']].append(samples[row['path']])
    duplicates=[rows for rows in groups.values() if len(rows)>1];cross=[rows for rows in duplicates if len({r['role'] for r in rows})>1]
    save(OUT/'duplicate_audit.json',dict(status='PASS' if not cross else 'REVIEW_REQUIRED',manifest_sha256=sha(MANIFEST),materialization_receipt_sha256=sha(ROOT/'data/visa_course/materialization.json'),image_files=len(samples),exact_byte_duplicate_groups=len(duplicates),cross_role_duplicate_groups=len(cross),cross_role_duplicates=cross,scope='Official compressed image bytes only; not perceptual near-duplicate detection'))


if __name__=='__main__':main()
