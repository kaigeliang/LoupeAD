"""Independent CPU loader/source/manifest smoke; no detector imports."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import ArchiveLoader, geometry


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--legacy-root', type=Path, required=True)
    args = p.parse_args()
    out = args.out_dir
    if (out/'checks.json').exists():
        raise ValueError('Refusing to overwrite checks.json')
    start = time.perf_counter()
    root = Path(__file__).resolve().parents[3]
    m = json.loads((out/'manifest.json').read_text())
    audit = json.loads((out/'audit.json').read_text())
    assert sha(out/'manifest.json') == audit['manifest_sha256']
    old = json.loads((root/'research/outputs/course_p1p2/manifest.json').read_text())
    assert all(m['classes'][c] == old['classes'][c] for c in old['classes'])
    pins = json.loads((root/'research/course/source_snapshots.json').read_text())['spot-diff']
    checked = {path: sha(args.legacy_root/'third_party/spot-diff'/path) == h for path,h in pins['files'].items()}
    assert all(checked.values())
    smoke = []
    with ArchiveLoader(args.archive) as loader:
        for cls in m['classes']:
            for label in (0, 1):
                sample = next(s for s in m['samples'] if s['class_name']==cls and s['label']==label)
                image,mask = loader.load(sample)
                assert image.size == mask.size and image.mode == 'RGB'
                assert set(np.unique(np.asarray(mask))) <= {0,255}
                shapes = {}
                for track in ('common448','native_ad448','native_ac518'):
                    transformed = geometry(image, track)
                    shapes[track] = list(transformed.size)
                    if track == 'native_ad448':
                        assert min(transformed.size)==448 and all(n%14==0 for n in transformed.size)
                    else:
                        size = 448 if track=='common448' else 518
                        assert transformed.size==(size,size)
                gt=mask.resize((448,448),Image.Resampling.NEAREST)
                assert set(np.unique(np.asarray(gt))) <= {0,255}
                smoke.append(dict(sample_id=sample['sample_id'],image=sample['image'],label=label,
                                  original_wh=list(image.size),geometry_wh=shapes,mask_eval_wh=list(gt.size)))
        last = next(s for s in m['samples'] if s['label']==1)
        failure_guards = {}
        for name,call in {
            'wrong_hash':lambda:loader._bytes(last['image'], '0'*64),
            'unsafe_path':lambda:loader._bytes('../escape'),
            'missing_anomaly_mask':lambda:loader.load({**last,'mask':None}),
            'unknown_label':lambda:loader.load({**last,'label':9}),
            'unknown_geometry':lambda:geometry(image,'undefined'),
        }.items():
            try:
                call()
            except ValueError:
                failure_guards[name]=True
            else:
                raise AssertionError(f'Guard did not reject {name}')
    result=dict(evidence_id='V12-CHECK-001',evidence_type='OUR_EXPERIMENT',verification_status='VERIFIED',
                scope='CPU loader and metadata only; no model parity or metrics',
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=time.perf_counter()-start,manifest_sha256=sha(out/'manifest.json'),
                audit_sha256=sha(out/'audit.json'),audit_integrity_status=audit['verification_status'],
                official_source_commit=pins['commit'],official_source_hash_checks=checked,
                old_six_class_specs_exact=True,smoke_samples=smoke,failure_guards=failure_guards,
                code_sha256={f:sha(Path(__file__).parent/f) for f in ('loader.py','checks.py')})
    with (out/'checks.json').open('x') as f:
        json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('verification_status','audit_integrity_status','elapsed_seconds')}))

if __name__=='__main__':
    main()
