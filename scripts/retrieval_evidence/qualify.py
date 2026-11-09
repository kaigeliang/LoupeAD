"""CPU-only cached official parity; no encoder, GT or trained detector evaluation."""
import argparse
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='6'

import importlib.metadata
from pathlib import Path
import platform
import time
import traceback

import numpy as np
import torch
import faiss
from scipy.ndimage import gaussian_filter

from scripts.crop_fusion import core as official
from .core import EvidenceHead,corrected_grid
from .retrieval import SourceBank,retrieve,normalize
from .runtime import ROOT,DESIGN,RESULT,CONTRACT,permission,read,write_new,sha,configure_cpu,CpuBudget,fresh_output


def feature_key(ds,image,angle=0):
    import hashlib
    return hashlib.sha256(f'{ds}|{image}|{angle}|whole'.encode()).hexdigest()[:24]


def qualify_cached(destination):
    contract=permission('cpu_qualification');contract_sha=sha(CONTRACT)
    limiter=configure_cpu();budget=CpuBudget();out=fresh_output(destination)
    started=time.monotonic();records=[];probes=[]
    try:
        write_new(out/'implementation_contract_snapshot.json',contract)
        inventory=read(ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json')
        parent=read(ROOT/'research/outputs/context_mixture_pilot_v1/contract.json')
        entries=inventory['entries'];lookup={e['key']:e for e in entries}
        if len(entries)!=587 or len(lookup)!=587:raise ValueError('Expected587 pinned whole caches')
        # Paths are pinned, not discovered from a test-data directory.
        old=Path(entries[0]['path']).parent.parent
        for name,h in parent['baseline_receipts'].items():
            if sha(old/name)!=h:raise RuntimeError('Baseline receipt changed: '+name)
        oldseal=read(old/'score_seal.json')
        for name,h in oldseal['files'].items():
            budget.check()
            if sha(old/name)!=h:raise RuntimeError('Baseline sealed file changed: '+name)
        oldrows={(r['dataset'],r['image']):r for r in read(old/'scores.json')}
        threshold=read(old/'thresholds.json')
        for entry in entries:
            budget.check()
            if sha(entry['path'])!=entry['sha256']:raise RuntimeError('Feature changed before parity')
        def load(sc,image,angle=0):
            e=lookup[feature_key(sc['dataset'],image,angle)]
            with np.load(e['path'],allow_pickle=False) as z:
                f=z['features'].copy();g=tuple(map(int,z['grid']))
                if list(g)!=e['grid'] or str(z['input_sha256'])!=e['input_sha256']:
                    raise RuntimeError('Feature input/geometry mismatch')
            normalize(f)  # finite, shape and nonzero norm guard
            return f,g
        head=EvidenceHead('full').eval()
        if any(bool(torch.count_nonzero(p)) for p in head.decoder.output[-1].parameters()):
            raise RuntimeError('Head is not identity initialized')
        normal_preflight=[]
        # All four first2normalcal qualifications precede any test-cache replay.
        for sc in parent['scope']:
            sources=[];raw=[]
            for image in sorted(sc['reference']):
                views=[]
                for angle in range(0,360,45):
                    f,g=load(sc,image,angle);views.append((angle,f,g));raw.append(f)
                sources.append(SourceBank(image,views))
            original_index=official.bank(raw)
            for image in sc['calibration'][:2]:
                budget.check();f,g=load(sc,image)
                keep=official.keep_mask(f,g,sc['official_query_masking'])
                match=retrieve(f,g,keep,sources)
                expected=official.distances(original_index,f,g,keep)
                err=float(np.abs(match.base-expected).max())
                if err>2e-5:raise RuntimeError('Original bank parity failed')
                selected=np.linspace(0,len(match.cells)-1,min(8,len(match.cells)),dtype=int)
                with torch.inference_mode():
                    z=head(match.evidence(selected)) if len(selected) else torch.empty(0)
                if len(z) and not bool((z==0).all()):raise RuntimeError('Actual head not identity')
                # Independent double precision full-bank distance, not norm/dot reuse.
                oracle=[];bank=original_index.reconstruct_n(0,original_index.ntotal).astype(np.float64)
                for j in selected:
                    cell=match.cells[j]
                    d=np.square(bank-match.query[cell].astype(np.float64)).sum(-1).min()*.5
                    oracle.append(abs(float(d)-float(match.base.ravel()[cell])))
                if max(oracle,default=0)>2e-5:raise RuntimeError('Fullbank oracle failed')
                normal_preflight.append(dict(dataset=sc['dataset'],image=image,grid_error=err,
                     actual_head_cells=len(selected),logit_abs_max=float(z.abs().max()) if len(z) else 0.,
                     fp64_distance_error=max(oracle,default=0)))
            # Retain bank objects for all459 plain-original NN identity replays.
            probes.append((sc,original_index))
        write_new(out/'normal_qualification.json',dict(status='PASS',rows=normal_preflight,
                      new_encoder_calls=0,optimizer_updates=0))
        cal={};max_native=0.;max_rendered=0.
        for sc,index in probes:
            ck=sc['dataset']+'/'+sc['class_name'];cal[ck]=[]
            for role in ('calibration','test'):
                for image in sc[role]:
                    budget.check();f,g=load(sc,image)
                    keep=official.keep_mask(f,g,sc['official_query_masking'])
                    base=official.distances(index,f,g,keep)
                    # Algebraic full-grid identity, plus actual head at the8normal
                    # probes above. Not a trained-head or all459 full-head forward.
                    changed=corrected_grid(torch.from_numpy(base),torch.zeros(g),torch.from_numpy(keep)).numpy()
                    if not np.array_equal(base,changed):raise RuntimeError('Identity changed original grid')
                    hw=sc['expected_assets'][image]['size_wh'][::-1]
                    rendered=gaussian_filter(official.whole_map(changed,hw),4)
                    oldrow=oldrows[sc['dataset'],image]
                    native=official.top1(changed);rs=official.top1(rendered)
                    en=abs(native-oldrow['scores']['AD_official'])
                    er=abs(rs-oldrow['scores']['W_map_top1'])
                    max_native=max(max_native,en);max_rendered=max(max_rendered,er)
                    if max(en,er)>2e-5:raise RuntimeError('Pinned score parity failed')
                    if role=='calibration':cal[ck].append(native)
                    if role=='test' and float(np.quantile(cal[ck],.95,method='linear'))!=threshold[ck]['AD_official']:
                        raise RuntimeError('Official calibration changed')
                    records.append(dict(dataset=sc['dataset'],class_name=sc['class_name'],image=image,
                                        role=role,native_error=en,rendered_error=er))
        if len(records)!=459:raise RuntimeError('Cache replay count mismatch')
        for e in entries:
            budget.check()
            if sha(e['path'])!=e['sha256']:raise RuntimeError('Feature changed after parity')
        permission('cpu_qualification')
        if sha(CONTRACT)!=contract_sha:raise RuntimeError('Implementation contract changed during qualification')
        result=dict(status='CACHED_OFFICIAL_IDENTITY_PASS',rows=records,normal_probes=normal_preflight,
                    all459_grid_identity='algebraic z0 correction, not full head forward',
                    all587_hashes_unchanged=True,thresholds_identical=True,
                    max_native_error=max_native,max_rendered_error=max_rendered,
                    encoder_calls=0,backbone_weights_loaded=0,optimizer_updates=0,GPU_calls=0,
                    RGB_or_GT_decodes=0,actual_head_forward_scope='8normalcal x up to8cells',
                    target_method_benefit='NOT_EVALUATED',
                    implementation_contract_sha256=contract_sha,
                    implementation_sources=contract['implementation_sources'],
                    frozen_inputs=contract['frozen_inputs'],
                    elapsed_seconds=time.monotonic()-started,
                    environment={k:importlib.metadata.version(k) for k in ('torch','numpy','faiss-cpu')},
                    platform=platform.platform())
        write_new(out/'qualification.json',result)
        return result
    except BaseException:
        write_new(out/'failure.json',dict(status='STOPPED',rows_completed=len(records),
                     elapsed_seconds=time.monotonic()-started,error=traceback.format_exc()))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();r=qualify_cached(a.output)
    print(r['status'],r['max_native_error'],r['max_rendered_error'],flush=True)


if __name__=='__main__':main()
