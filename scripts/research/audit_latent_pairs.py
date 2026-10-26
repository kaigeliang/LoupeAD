"""CPU direct-distance audit of sparse latent sampling and full reference search.

Checks every saved residual norm and a fixed first/last query per class/seed
against the complete 131072-vector bank using direct subtraction, independently
of the production q^2+n^2-2qn matching expression. Never loads torch.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,sys,time
from pathlib import Path
import numpy as np
from prepare_latent_probe import sha,read,save
from export_crop_features import time_limit

def audit(stage,encoded,matched,output):
    assert not output.exists();started=time.monotonic();p=read(stage/'protocol.json');req=read(stage/'request.json.gz');er=read(encoded/'receipt.json');mr=read(matched/'receipt.json')
    assert er['protocol_sha256']==mr['protocol_sha256']==sha(stage/'protocol.json')
    assert sha(encoded/'receipt.json')==mr['encoder_receipt_sha256']
    for root,receipt in ((encoded,er),(matched,mr)):
        for n,h in receipt['artifacts'].items():assert sha(root/n)==h,n
    v=np.load(matched/'vectors.npz');q=v['query'];n=v['normal'];d=v['distance'];ix=v['bank_index'];saved=np.load(encoded/'query_vectors.npy')
    assert np.array_equal(q,saved) and q.shape==(11520,384)
    assert np.max(np.abs(np.linalg.norm(q.astype(float)-n.astype(float),axis=1)-d))<1e-12
    assert np.max(np.abs(np.linalg.norm(q.astype(float),axis=1)-1))<1e-6
    assert np.max(np.abs(np.linalg.norm(n.astype(float),axis=1)-1))<1e-6
    refs=read(encoded/'references.json');rows=[]
    for cls,seeds in sorted(req['reference_ids'].items()):
        for seed,ids in sorted(seeds.items()):
            bank=np.concatenate([np.load(encoded/refs[image]['path'],mmap_mode='r').reshape(-1,384) for image in ids]);assert bank.shape==(131072,384)
            group=np.array([i for i,r in enumerate(req['queries']) if r['class_name']==cls and r['seed']==int(seed)])
            assert np.array_equal(bank[ix[group]],n[group])
            for i in (int(group[0]),int(group[-1])):
                # Direct subtraction evaluated in chunks; no matrix-product or
                # production nearest() helper participates in this oracle.
                dist=np.empty(len(bank))
                for start in range(0,len(bank),4096):
                    delta=bank[start:start+4096].astype(float)-q[i].astype(float)
                    dist[start:start+len(delta)]=np.sqrt(np.sum(delta*delta,axis=1))
                j=int(np.argmin(dist));assert j==ix[i] and abs(dist[j]-d[i])<1e-12
                rows.append(dict(class_name=cls,seed=int(seed),query_index=i,bank_index=j,distance_error=float(abs(dist[j]-d[i]))))
            del bank
    assert len(rows)==36 and 'torch' not in sys.modules
    save(output,dict(status='PASS_FULL_BANK_DIRECT_DISTANCE_AUDIT',source_sha256=sha(__file__),protocol_sha256=sha(stage/'protocol.json'),encoded_receipt_sha256=sha(encoded/'receipt.json'),matched_receipt_sha256=sha(matched/'receipt.json'),all_residual_norms_checked=11520,all_neighbor_vector_identities_checked=11520,complete_bank_query_checks=36,bank_rows=131072,maximum_direct_error=max(r['distance_error'] for r in rows),rows=rows,elapsed_seconds=time.monotonic()-started,GPU_calls=0,encoder_calls=0))
    print(read(output)['status'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('stage','encoded','matched','output'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    with time_limit(300):audit(a.stage,a.encoded,a.matched,a.output)
