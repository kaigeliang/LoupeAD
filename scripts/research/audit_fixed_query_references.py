"""Audit saved fixed-query matches and seal a fresh verified result directory.

Also recovers fully written arrays after a receipt-only serialization failure.
Never trusts an unfinished receipt: reconstructs all neighbors/distances/angles,
checks all original matches and 108 complete banks with direct subtraction.
No NN production rerun, fit, prediction, encoder, or source-data mutation.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path
import numpy as np
from match_fixed_query_references import read,save,sha


def run(protocol,request,encoded,old_matched,raw,out):
    assert not out.exists()
    started=time.monotonic();p=read(protocol);req=read(request);refs=read(encoded/'references.json')
    assert sha(request)==p['request_sha256']
    assert sha(encoded/'references.json')==p['references_sha256']
    assert sha(encoded/'query_vectors.npy')==p['query_sha256']
    assert sha(old_matched/'vectors.npz')==p['old_vectors_sha256']
    for r in refs.values():assert sha(encoded/r['path'])==r['sha256']
    q=np.load(encoded/'query_vectors.npy',allow_pickle=False)
    old=dict(np.load(old_matched/'vectors.npz',allow_pickle=False))
    v=dict(np.load(raw/'matches.npz',allow_pickle=False))
    assert np.array_equal(q,old['query']) and q.shape==(11520,384)
    assert v['distance'].shape==v['bank_index'].shape==(11520,3)
    assert v['bank_index'].dtype.kind=='i' and ((v['bank_index']>=0)&(v['bank_index']<131072)).all()
    assert all(np.isfinite(x).all() for x in v.values())
    seeds=p['target_reference_seeds'];neighbors=np.empty((11520,3,384),np.float32)
    direct_rows=[];own_count=0;max_distance_error=0.
    for cls,seed_ids in sorted(req['reference_ids'].items()):
        ii=np.array([i for i,r in enumerate(req['queries']) if r['class_name']==cls])
        for si,seed in enumerate(seeds):
            bank=np.concatenate([np.load(encoded/refs[name]['path'],mmap_mode='r').reshape(-1,384) for name in seed_ids[str(seed)]])
            assert bank.shape==(131072,384)
            neighbors[ii,si]=bank[v['bank_index'][ii,si]]
            direct_norm=np.sqrt(np.sum((q[ii].astype(float)-neighbors[ii,si].astype(float))**2,axis=1))
            max_distance_error=max(max_distance_error,float(np.max(abs(direct_norm-v['distance'][ii,si]))))
            own=np.array([i for i in ii if req['queries'][i]['seed']==seed]);own_count+=len(own)
            assert np.array_equal(neighbors[own,si],old['normal'][own])
            assert np.array_equal(v['bank_index'][own,si],old['bank_index'][own])
            assert np.array_equal(v['distance'][own,si],old['distance'][own])
            for source in seeds:
                ss=[int(i) for i in ii if req['queries'][i]['seed']==source]
                for i in (ss[0],ss[-1]):
                    distances=np.empty(len(bank))
                    for offset in range(0,len(bank),4096):
                        delta=bank[offset:offset+4096].astype(float)-q[i].astype(float)
                        distances[offset:offset+len(delta)]=np.sqrt(np.sum(delta*delta,axis=1))
                    at=int(np.argmin(distances))
                    assert at==v['bank_index'][i,si]
                    assert abs(distances[at]-v['distance'][i,si])<1e-12
                    direct_rows.append(dict(class_name=cls,source_seed=source,target_seed=seed,
                                            query_index=i,bank_index=at,error=float(abs(distances[at]-v['distance'][i,si]))))
            del bank
    assert own_count==11520 and len(direct_rows)==108 and max_distance_error<1e-12
    residual=q[:,None].astype(float)-neighbors.astype(float)
    norms=np.sqrt(np.sum(residual*residual,axis=2))
    assert np.array_equal(norms>1e-12,v['nonzero']) and v['nonzero'].all()
    u=residual/norms[:,:,None];pairs=[(0,1),(0,2),(1,2)]
    cosine=np.stack([np.einsum('ij,ij->i',u[:,a],u[:,b]) for a,b in pairs],axis=1)
    displacement=np.stack([np.sqrt(np.sum((neighbors[:,a].astype(float)-neighbors[:,b].astype(float))**2,axis=1)) for a,b in pairs],axis=1)
    cosine_error=float(np.max(abs(cosine-v['residual_cosine'])))
    displacement_error=float(np.max(abs(displacement-v['normal_displacement'])))
    # Second formula: cosine law for residuals sharing exactly the same query.
    law=np.stack([(norms[:,a]**2+norms[:,b]**2-displacement[:,j]**2)/(2*norms[:,a]*norms[:,b]) for j,(a,b) in enumerate(pairs)],axis=1)
    law_error=float(np.max(abs(law-v['residual_cosine'])))
    assert cosine_error<1e-12 and displacement_error<1e-12 and law_error<1e-12
    assert not any(m in sys.modules for m in ('torch','sklearn','tensorflow'))
    out.mkdir()
    for name in ('matches.npz','bank_groups.json'):
        shutil.copyfile(raw/name,out/name);assert sha(raw/name)==sha(out/name)
    save(out/'direct_audit.json',dict(status='PASS_RECONSTRUCTED_MATCHES_AND_DIRECTIONS',
        rows=direct_rows,all_distance_checks=34560,original_matches_exact=11520,
        direction_cosine_checks=34560,cosine_law_checks=34560,
        max_distance_error=max_distance_error,max_cosine_error=cosine_error,
        max_cosine_law_error=law_error,max_displacement_error=displacement_error))
    save(out/'recovery.json',dict(reason='Original matcher wrote matches and bank groups but direct_audit JSON serialization rejected numpy.int64 query_index. Original arrays, failure and source retained.',
        raw_directory=str(raw),raw_artifacts={x.name:sha(x) for x in raw.iterdir() if x.is_file()},
        auditor_sha256=sha(__file__),production_NN_reruns=0,model_fits=0,GPU_calls=0,
        scientific_protocol_changed=False,all_saved_neighbors_reconstructed=True))
    save(out/'receipt.json',dict(status='COMPLETE_FIXED_QUERY_REFERENCE_MATCH_CPU',
        protocol_sha256=sha(protocol),source_sha256=p['matching_source_sha256'],
        finalization_source_sha256=sha(__file__),recovered_after_receipt_serialization_failure=True,
        queries=11520,matches=34560,target_banks_per_query=3,original_matches_exact=own_count,
        reference_hashes_verified=71,direct_full_bank_checks=len(direct_rows),zero_residual_rows=0,
        GT_read=False,query_hash_unchanged=sha(encoded/'query_vectors.npy')==p['query_sha256'],
        audit_wall_seconds=time.monotonic()-started,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,encoder_calls=0,model_fits=0,prediction_calls=0,
        artifacts={x.name:sha(x) for x in out.iterdir()}))
    print(json.dumps(read(out/'receipt.json')),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','request','encoded','old-matched','raw','output'):
        a.add_argument('--'+name,type=Path,required=True)
    args=a.parse_args();run(args.protocol,args.request,args.encoded,args.old_matched,args.raw,args.output)
