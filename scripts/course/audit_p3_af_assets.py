"""Check canonical RGB cache against original images; hash GT without decoding it."""
from pathlib import Path
import gzip
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from research.course.common import read,save,sha,key,DATA,RUN,MANIFEST
from scripts.course.run_p3_af import OUT

def main():
    m=read(MANIFEST);material={x['path']:x['sha256'] for x in read(ROOT/'data/visa_course/materialization.json')['files']}
    images={x for spec in m['classes'].values() for x in spec['calibration']+spec['test']}
    images|={x for spec in m['classes'].values() for seed in [17,29,43] for x in spec['references'][str(seed)]['4']}
    files={}
    for image in sorted(images):
        with Image.open(DATA/image) as im:rgb=np.asarray(im.convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
        path=RUN/'rgb448'/f'{key(image)}.npy';cached=np.load(path)
        assert np.array_equal(rgb,cached),image
        files[str(path.relative_to(ROOT))]=sha(path)
    masks=[s['mask'] for s in m['samples'] if s['role']=='test' and s['mask']]
    for mask in masks:
        digest=sha(DATA/mask);assert digest==material[mask],mask;files[str((DATA/mask).relative_to(ROOT))]=digest
    with gzip.open(OUT/'additional_asset_inventory.json.gz','wt') as f:json.dump(files,f)
    save(OUT/'asset_audit.json',dict(status='PASS',rgb_caches=len(images),gt_files=len(masks),gt_decode_calls=0,
        audit_order='additional RGB/GT content check during prediction, before real GT evaluation; initial input audit already checked raw JPEG/features/maps',
        source_sha256=sha(Path(__file__)),inventory_sha256=sha(OUT/'additional_asset_inventory.json.gz'),completed_unix=time.time()))
    print('RGB_GT_HASH_PASS',len(images),len(masks),flush=True)

if __name__=='__main__':main()
