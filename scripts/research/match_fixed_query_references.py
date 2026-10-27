"""CPU-only exact 1NN for fixed saved queries against three existing K4 banks.

No image/label loading, model, fitting, or encoder. Each query is held identical
across target reference seeds; its original seed only identifies the old peak.
All three banks have 131072 rows. Output indices plus authenticated bank inputs
are sufficient to recover every neighbor without saving another feature copy.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import gzip
import hashlib
import json
import resource
import signal
import sys
import time
from pathlib import Path
import numpy as np
from latent_probe_core import nearest, checks


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    with (gzip.open(p, 'rt') if str(p).endswith('.gz') else open(p)) as f:
        return json.load(f)


def save(p, data):
    Path(p).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def run(protocol, request, encoded, old_matched, out):
    assert not out.exists()
    started = time.monotonic()
    p = read(protocol)
    assert sha(__file__) == p['matching_source_sha256']
    assert sha(Path(__file__).with_name('latent_probe_core.py')) == p['core_source_sha256']
    assert sha(request) == p['request_sha256']
    assert sha(encoded/'references.json') == p['references_sha256']
    assert sha(encoded/'query_vectors.npy') == p['query_sha256']
    assert sha(old_matched/'vectors.npz') == p['old_vectors_sha256']
    req, refs = read(request), read(encoded/'references.json')
    assert len(refs) == 71
    for r in refs.values():
        assert sha(encoded/r['path']) == r['sha256']
    q = np.load(encoded/'query_vectors.npy', allow_pickle=False)
    old = dict(np.load(old_matched/'vectors.npz', allow_pickle=False))
    assert q.shape == (11520,384) and np.array_equal(q, old['query'])
    assert np.isfinite(q).all()
    assert checks()['status'].startswith('PASS')
    out.mkdir()
    seeds = p['target_reference_seeds']
    normals = np.full((len(q),3,384), np.nan, np.float32)
    distances = np.full((len(q),3), np.nan)
    indices = np.full((len(q),3), -1, np.int64)
    audit, groups = [], []
    parity_rows = 0
    for cls, seed_ids in sorted(req['reference_ids'].items()):
        ii = np.array([i for i,r in enumerate(req['queries']) if r['class_name']==cls])
        for si, seed in enumerate(seeds):
            ids = seed_ids[str(seed)]
            assert len(ids) == len(set(ids)) == 4
            bank = np.concatenate([np.load(encoded/refs[x]['path'], mmap_mode='r').reshape(-1,384) for x in ids])
            assert bank.shape == (131072,384) and np.isfinite(bank).all()
            d, j = nearest(q[ii], bank, q_chunk=128, b_chunk=4096)
            distances[ii,si], indices[ii,si], normals[ii,si] = d, j, bank[j]
            own = np.array([i for i in ii if req['queries'][i]['seed']==seed])
            assert np.array_equal(indices[own,si], old['bank_index'][own])
            assert np.array_equal(normals[own,si], old['normal'][own])
            assert np.array_equal(distances[own,si], old['distance'][own])
            parity_rows += len(own)
            # First and last query for EACH source seed checked against all bank
            # vectors by direct subtraction (not the matrix-product matcher).
            for source in seeds:
                selected = [i for i in ii if req['queries'][i]['seed']==source]
                for i in (selected[0], selected[-1]):
                    direct = np.empty(len(bank))
                    for b in range(0,len(bank),4096):
                        delta = bank[b:b+4096].astype(float)-q[i].astype(float)
                        direct[b:b+len(delta)] = np.sqrt(np.sum(delta*delta,axis=1))
                    at = int(np.argmin(direct))
                    assert at == indices[i,si] and abs(direct[at]-distances[i,si])<1e-12
                    audit.append(dict(class_name=cls, source_seed=source, target_seed=seed,
                                      query_index=i, bank_index=at, error=float(abs(direct[at]-distances[i,si]))))
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
            assert rss < p['resources']['max_RSS_bytes']
            groups.append(dict(class_name=cls,target_seed=seed,reference_ids=ids,
                               queries=len(ii),bank_rows=len(bank)))
            del bank
            print(json.dumps(dict(stage='CPU_fixed_query_match',class_name=cls,
                                  target_seed=seed,seconds=time.monotonic()-started,RSS_bytes=rss)),flush=True)
    assert parity_rows==11520 and len(audit)==108
    residual = q[:,None,:].astype(float)-normals.astype(float)
    norm = np.linalg.norm(residual,axis=2)
    assert np.max(abs(norm-distances))<1e-12
    nonzero = norm>1e-12
    u = np.divide(residual,norm[:,:,None],out=np.zeros_like(residual),where=nonzero[:,:,None])
    pair_order = [(0,1),(0,2),(1,2)]
    cosine = np.stack([np.sum(u[:,a]*u[:,b],axis=1) for a,b in pair_order],axis=1)
    displacement = np.stack([np.linalg.norm(normals[:,a].astype(float)-normals[:,b].astype(float),axis=1)
                             for a,b in pair_order],axis=1)
    assert np.isfinite(distances).all() and np.isfinite(cosine).all() and (indices>=0).all()
    cosine = np.clip(cosine,-1,1)
    np.savez_compressed(out/'matches.npz',distance=distances,bank_index=indices,
                        residual_cosine=cosine,normal_displacement=displacement,nonzero=nonzero)
    save(out/'bank_groups.json',groups)
    save(out/'direct_audit.json',dict(status='PASS_108_FULL_BANK_DIRECT_CHECKS',rows=audit))
    assert sha(encoded/'query_vectors.npy')==p['query_sha256']
    assert not any(x in sys.modules for x in ('torch','sklearn','tensorflow'))
    save(out/'receipt.json',dict(status='COMPLETE_FIXED_QUERY_REFERENCE_MATCH_CPU',
        protocol_sha256=sha(protocol),source_sha256=sha(__file__),queries=len(q),
        target_banks_per_query=3,matches=int(distances.size),original_matches_exact=parity_rows,
        direct_full_bank_checks=len(audit),zero_residual_rows=int(np.sum(~nonzero.all(1))),
        reference_hashes_verified=71,GT_read=False,query_hash_unchanged=True,
        pair_order=[[seeds[a],seeds[b]] for a,b in pair_order],
        wall_seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        numpy=np.__version__,GPU_calls=0,encoder_calls=0,model_fits=0,prediction_calls=0,
        artifacts={x.name:sha(x) for x in out.iterdir()}))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','request','encoded','old-matched','output'):
        a.add_argument('--'+name,type=Path,required=True)
    args=a.parse_args()
    def timeout(*_):
        raise TimeoutError('CPU matching exceeded frozen wall budget')
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(read(args.protocol)['resources']['wall_limit_seconds'])
    try:
        run(args.protocol,args.request,args.encoded,args.old_matched,args.output)
    except BaseException as e:
        if args.output.exists():
            save(args.output/'failure.json',dict(error=repr(e),GPU_calls=0))
        raise
