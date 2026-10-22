"""Collect portable, non-weight D043 diagnostics after fixed evaluation completes."""
from pathlib import Path
import csv
import gzip
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha
from scripts.course.run_p3_af import OUT,WORK

def main():
    assert read(OUT/'evaluation_receipt.json')['status']=='COMPLETE'
    files=sorted((OUT/'evaluation_parts').glob('*_components.csv'))
    assert len(files)==72
    components=0
    with gzip.open(OUT/'components.csv.gz','wt',newline='') as stream:
        writer=None
        for path in files:
            with path.open() as f:
                rr=csv.DictReader(f)
                if writer is None:writer=csv.DictWriter(stream,fieldnames=rr.fieldnames);writer.writeheader()
                for row in rr:writer.writerow(row);components+=1
    parts={str(p.relative_to(OUT)):sha(p) for p in (OUT/'evaluation_parts').iterdir() if p.is_file()}
    save(OUT/'evaluation_parts_manifest.json',parts)
    heads=[];transfers=[];banks=[];bank_indices=[]
    for path in sorted((WORK/'heads').glob('*/*.json')):
        value=read(path)
        if path.stem.endswith('transfer'):transfers.append(dict(path=str(path.relative_to(WORK)),results=value))
        else:heads.append(value)
    for path in sorted((WORK/'banks').glob('*/*.json')):
        value=read(path);banks.append(value)
        with np.load(path.with_suffix('.npz')) as z:
            bank_indices.append(dict(class_name=value['class_name'],seed=value['seed'],references=value['references'],
                bank_npz_sha256=value['sha256'],indices={k:z[k].tolist() for k in ['Bmask','Bdilate','E50','E25','Erandom']}))
    save(OUT/'heads_metadata.json',heads);save(OUT/'synthetic_transfer.json',transfers);save(OUT/'banks_metadata.json',banks)
    with gzip.open(OUT/'bank_selection_manifest.json.gz','wt') as f:json.dump(bank_indices,f)
    metadata=[read(p) for p in sorted((WORK/'features').glob('*.json'))]
    with gzip.open(OUT/'feature_metadata.json.gz','wt') as f:json.dump(metadata,f)
    logs=WORK/'logs'
    test_text=(logs/'tests.log').read_text()
    assert 'Ran 7 tests' in test_text and test_text.rstrip().endswith('OK')
    save(OUT/'tests_receipt.json',dict(status='PASS',tests=7,command='python -m unittest discover -s tests -p test_p3_af*.py',
        log=test_text,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'tests/test_p3_af.py',ROOT/'tests/test_p3_af_evaluation.py']}))
    save(OUT/'portable_collection_receipt.json',dict(status='COMPLETE',component_rows=components,
        head_records=len(heads),transfer_sets=len(transfers),banks=len(banks),feature_metadata=len(metadata),
        source_sha256=sha(Path(__file__)),completed_unix=time.time(),
        weights='No checkpoint, raw RGB or feature arrays redistributed; retained under runs/course_p3_af_v1'))
    print('PORTABLE',components,len(heads),len(metadata),flush=True)

if __name__=='__main__':main()
