"""Normal-only fixed paired exposure and local-contrast input probe; CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from common import ROOT, OUT, save_json, sha256

PROTOCOL=ROOT/'research/outputs/exposure_input_probe_v1/protocol.json'


def scaled(image, factor):
    return np.clip(np.rint(image.astype(np.float64)*factor),0,255).astype(np.uint8)


def normalize(image, method):
    x=image.astype(np.float64)/255.0
    lum=x @ np.array([0.2126,0.7152,0.0722], dtype=np.float64)
    statistic=float(np.median(lum) if method=='median' else np.mean(lum))
    gain=float(np.clip(0.5/max(statistic,0.01),0.5,2.0))
    return np.clip(x*gain,0,1),gain


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    out=args.output.resolve()
    if ROOT/'runs' not in out.parents or out.exists(): raise ValueError('REQUIRES_NEW_RUN_DIRECTORY')
    protocol=json.loads(PROTOCOL.read_text())
    if protocol['runner_sha256']!=sha256(__file__): raise ValueError('RUNNER_HASH_MISMATCH')
    for name,expected in protocol['input_sha256'].items():
        if sha256(ROOT/name)!=expected: raise ValueError('INPUT_MANIFEST_HASH_MISMATCH')
    selection=json.loads((OUT/'selection_manifest.json').read_text()); prepared=json.loads((OUT/'prepared_files.json').read_text())
    by_path={r['local_path']:r for r in prepared['files']}
    expected=[]
    for cls in protocol['classes']:
        paths=selection['classes'][cls]['calibration']
        if len(paths)!=32 or len(set(paths))!=32: raise ValueError('CALIBRATION_ID_MISMATCH')
        for image in paths:
            name='data/visa_p1/raw/'+image
            record=by_path[name]
            if record['mode']!='RGB' or sha256(ROOT/name)!=record['sha256']: raise ValueError('NORMAL_HASH_MISMATCH')
            expected.append((cls,image,name,record['sha256']))
    if len(expected)!=128 or len({x[1] for x in expected})!=128: raise ValueError('IMAGE_COUNT_MISMATCH')
    out.mkdir(parents=True)
    rows=[]
    for cls,image,name,digest in expected:
        bgr=cv2.imread(str(ROOT/name),cv2.IMREAD_COLOR)
        if bgr is None: raise ValueError('IMAGE_READ_FAIL')
        rgb=cv2.cvtColor(cv2.resize(bgr,(448,448),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
        raw=rgb.astype(np.float64)/255.0
        base={method:normalize(rgb,method) for method in ('median','mean')}
        for cond,factor in (('dim',.7),('bright',1.3)):
            transformed=scaled(rgb,factor); test=transformed.astype(np.float64)/255.
            row={'class':cls,'image':image,'sha256':digest,'condition':cond,
                 'raw_drift':float(np.mean(np.abs(raw-test))),
                 'saturated_channel_fraction':float(np.mean(rgb.astype(np.float64)*factor>255))}
            for method in ('median','mean'):
                z,gain=normalize(transformed,method)
                row[method+'_drift']=float(np.mean(np.abs(base[method][0]-z)))
                row[method+'_gain']=gain
            rows.append(row)
        for sign in (-1,1):
            edited=rgb.copy(); region=edited[112:120,112:120].astype(np.int16)
            edited[112:120,112:120]=np.clip(region+sign*26,0,255).astype(np.uint8)
            difference=np.abs(edited[112:120,112:120].astype(np.float64)-rgb[112:120,112:120])/255.
            raw_delta=float(difference.mean()); row={'class':cls,'image':image,'sha256':digest,'polarity':sign,'raw_local_delta':raw_delta}
            for method in ('median','mean'):
                z,_=normalize(edited,method)
                row[method+'_local_delta']=float(np.abs(z[112:120,112:120]-base[method][0][112:120,112:120]).mean())
            rows.append(row)
    save_json(out/'rows.json',rows)
    save_json(out/'receipt.json',{'status':'COMPLETE','normal_images':len(expected),'rows':len(rows),'new_forward_images':0,
              'development_mask_files_opened':0,'anomaly_images_opened':0,'confirmation_images_opened':0,
              'protocol_sha256':sha256(PROTOCOL),'rows_sha256':sha256(out/'rows.json')})
    print(json.dumps(json.loads((out/'receipt.json').read_text()),indent=2))

if __name__=='__main__': main()
