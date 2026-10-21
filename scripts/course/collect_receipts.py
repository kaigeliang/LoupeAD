"""Collect compact raw execution evidence without copying images or weights."""
from pathlib import Path
import shutil,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import RUN,PROTOCOL,MANIFEST,read,save,sha
OUT=ROOT/'research/outputs/course_p1p2'


def main():
    dest=OUT/'execution';dest.mkdir(exist_ok=True);sources=[]
    sources+=list(RUN.glob('*_complete.json'))+list(RUN.glob('*_parity.json'))
    sources+=[RUN/'pipeline.log']
    sources+=list((RUN/'ae').glob('*/training_complete.json'))+list((RUN/'ae').glob('*/learning_curve.json'))
    sources+=list((RUN/'banks').glob('*/*.json'))
    for source in sources:
        target=dest/source.relative_to(RUN);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    save(dest/'receipt.json',dict(status='RAW_EXECUTION_RECEIPTS_COLLECTED',protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),files={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file() and p.name!='receipt.json'},timing_note='Stage elapsed times may include verified cached records after scoped recovery. Use isolated benchmark tables for latency, not the last resumed stage wall time. AE learning curves include actual epoch seconds and selected normal-only validation loss. Raw pipeline.log retains earlier setup/resume errors; final status must be checked separately.'))


if __name__=='__main__':main()
