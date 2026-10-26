"""Same-author CPU audit: direct distances and independent RGB block arithmetic.

Run on the cache host after the score seal. --run points to the directory
containing rgb_context_probe.py, request.json.gz and output/; --queries is a
JSON list of fixed blob keys. Original outputs are never modified.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda:f.read(8<<20), b''):
            h.update(b)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def k(r):
    return r['class_name'], int(r['seed']), r['condition'], r['image'], int(r['blob_id'])


def independent_descriptor(rgb, xy):
    x, y = xy
    p = np.pad(rgb, ((28,28),(28,28),(0,0)), mode='reflect')[y:y+56, x:x+56].astype(np.float64)/255
    b = np.array([p[7*j:7*j+7,7*i:7*i+7].mean(axis=(0,1)) for j in range(8) for i in range(8)])
    keep = [j*8+i for j in range(8) for i in range(8) if not (3<=j<5 and 3<=i<5)]
    mean = b[keep].mean(axis=0)
    scale = max(float(np.sqrt(((b[keep]-mean)**2).mean())), .05)
    return ((b[keep]-mean)/scale).ravel(), ((b-mean)/scale).ravel(), (p[21:35,21:35].reshape(196,3)-mean)/scale


def nearest(q, gallery, excluded):
    # Direct float64 differences, no expanded dot-product identity.
    d = ((gallery.astype(np.float64)-q.astype(np.float64))**2).sum(axis=1).reshape(50,1024)
    if excluded >= 0:
        d[excluded] = np.inf
    patch = d.argmin(axis=1)
    images = np.argsort(d[np.arange(50),patch], kind='stable')[:5]
    return images*1024+patch[images], d[images,patch[images]]/len(q)


def error(z, bank, ids):
    a = np.sqrt(((z.astype(np.float64)[None]-bank[ids].astype(np.float64))**2).mean(axis=2))
    return np.sort(a,axis=1)[:,-20:].mean(axis=1).min()


def run(root, run_dir, query_path, output):
    assert not output.exists()
    req = json.load(gzip.open(run_dir/'request.json.gz','rt'))
    receipt = json.loads((run_dir/'output/receipt.json').read_text())
    assert sha(run_dir/'rgb_context_probe.py') == receipt['source_sha256']
    assert sha(root/'geometry.py') == req['root_pins']['geometry.py']
    producer = load_module('sealed_rgb_producer', run_dir/'rgb_context_probe.py')
    geometry = load_module('sealed_geometry', root/'geometry.py')
    queries = json.loads(query_path.read_text())
    selected = {tuple(x) for x in queries}
    details = []
    for cls in sorted({x[0] for x in selected}):
        item = req['classes'][cls]
        bank_path = run_dir/'output/galleries'/(cls+'.npz')
        assert sha(bank_path) == receipt['gallery'][cls]['sha256']
        with np.load(bank_path) as data:
            bank = {n:data[n] for n in data.files}
        saved = json.loads((run_dir/'output'/(cls+'_scores.json')).read_text())
        saved += json.loads((run_dir/'output/normal_scores.json').read_text())
        saved = {k(r):r for r in saved}
        for query in item['queries']:
            if k(query) not in selected:
                continue
            rgb = geometry.load_views(root,query['image'],query['condition'])[0]
            c,f,z = producer.describe(rgb,[query['peak_xy']])
            other = independent_descriptor(rgb,query['peak_xy'])
            descriptor_error = max(float(np.max(np.abs(x[0]-y))) for x,y in zip((c,f,z),other))
            excluded = item['fit_images'].index(query['image']) if query['image'] in item['fit_images'] else -1
            ic,dc = nearest(c[0],bank['context'],excluded)
            iw,dw = nearest(f[0],bank['whole'],excluded)
            si = ic//1024*1024+bank['permutation'][ic%1024]
            result = dict(CTX_RESID=error(z[0],bank['center'],ic),FULL_RESID=error(z[0],bank['center'],iw),
                          SHUFFLED_RESID=error(z[0],bank['center'],si),FULL_DISTANCE=float(dw[0]),CONTEXT_DISTANCE=float(dc[0]))
            original = saved[k(query)]
            gaps = {name:abs(value-original['scores'][name]) for name,value in result.items()}
            # Rebuild the persisted witness patch, independently checking gallery/image mapping.
            wi = item['fit_images'].index(original['witness_image'])
            wx,wy = original['witness_xy']
            index = wi*1024+((wy-7)//14)*32+(wx-7)//14
            normal_rgb = geometry.load_views(root,original['witness_image'],'clean')[0]
            rebuilt = independent_descriptor(normal_rgb,(wx,wy))
            gallery_error = max(float(np.max(np.abs(bank[name][index]-a))) for name,a in zip(('context','whole','center'),rebuilt))
            details.append(dict(key=list(k(query)),descriptor_error=descriptor_error,gallery_descriptor_error=gallery_error,score_absolute_error=gaps))
        del bank
    assert len(details) == len(selected)
    max_descriptor = max(max(r['descriptor_error'],r['gallery_descriptor_error']) for r in details)
    max_score = max(max(r['score_absolute_error'].values()) for r in details)
    ok = max_descriptor <= 2e-5 and max_score <= 2e-4
    assert not any(n in sys.modules for n in ('torch','cupy'))
    result = dict(status='PASS_SAME_AUTHOR_NUMERIC_AUDIT' if ok else 'NUMERIC_DISCREPANCY_REQUIRES_DIAGNOSIS',
        source_sha256=sha(Path(__file__)),score_receipt_sha256=sha(run_dir/'output/receipt.json'),query_sha256=sha(query_path),
        sample_count=len(details),max_descriptor_absolute_error=max_descriptor,max_score_absolute_error=max_score,
        thresholds=dict(descriptor_atol=2e-5,score_atol=2e-4),details=details,GPU_calls=0,
        limitations='Bounded same-author audit; source descriptor reused only after independent arithmetic check. Does not certify all ties or unseen queries.')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='details'},indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','run','queries','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args()
    run(a.root,a.run,a.queries,a.output)
