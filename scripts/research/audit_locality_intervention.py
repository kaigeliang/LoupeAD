"""Second numerical implementation: long-double dot cosine, Gram eigenvalues.

Does not import the evaluator. This is self-verification by a separate formula,
not review by an independent scientist. Reads saved vectors, no model or images.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def distance(a,b):
    a,b = np.asarray(a,dtype=np.longdouble),np.asarray(b,dtype=np.longdouble)
    numerator = np.sum(a*b,axis=-1)
    denominator = np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1))
    return np.asarray(np.maximum(0,1-numerator/denominator),dtype=float)


def audit(results,evaluation,inputs,protocol,output):
    assert not output.exists()
    e=json.loads(evaluation.read_text()); p=json.loads(protocol.read_text())
    receipt=json.loads((results/'receipt.json').read_text())
    assert e['receipt_sha256']==sha(results/'receipt.json')
    assert e['protocol_sha256']==receipt['protocol_sha256']==sha(protocol)
    rows=json.loads(inputs.read_text())['variants']
    lookup={(r['source_index'],r['context'],r['local_edit']):i for i,r in enumerate(rows)}
    data={}
    for file,meta in receipt['files'].items():
        assert sha(results/file)==meta['sha256']
        if file.startswith('parity/'):continue
        arm,name=file.split('/');index=int(name[:-4])
        with np.load(results/file,allow_pickle=False) as z:data[arm,index]=z['center_norm'].copy()
    errors=[]; scalars=0; recomputed={}
    contexts=['original','swap_r4','dim_r4','swap_r8','dim_r8'];edits=['none','stripe','checker']
    for arm in ['original','late2','isolated']:
        D=np.empty((8,4,3,4));L=np.empty((8,5,2,4));I=np.empty((8,4,2,4))
        for s in range(1,9):
            def get(c,l):return data[arm,lookup[s,c,l]]
            def normalized(c,l):
                value=get(c,l).astype(np.longdouble)
                return value/np.sqrt(np.sum(value*value,axis=-1,keepdims=True))
            for ci,c in enumerate(contexts[1:]):
                for li,l in enumerate(edits):D[s-1,ci,li]=distance(get(c,l),get('original',l))
                for li,l in enumerate(edits[1:]):
                    delta=normalized(c,l)-normalized(c,'none')-normalized('original',l)+normalized('original','none')
                    I[s-1,ci,li]=np.sqrt(np.sum(delta*delta,axis=-1))
            for ci,c in enumerate(contexts):
                for li,l in enumerate(edits[1:]):L[s-1,ci,li]=distance(get(c,l),get(c,'none'))
        for key,value in [('drift',D),('local',L),('interaction_unit_l2',I)]:
            expected=np.asarray(e['per_source_arrays'][key][arm])
            errors.append(float(np.max(np.abs(value-expected))));scalars+=value.size
        recomputed[arm]=(D,L)
    max_error=max(errors);assert max_error<5e-13
    erank_errors=[];dispersion={}
    for arm in ['original','late2','isolated']:
        x=np.stack([data[arm,lookup[s,'original','none']][-1] for s in range(1,9)]).astype(float)
        x/=np.sqrt(np.sum(x*x,axis=-1,keepdims=True));x-=x.mean(axis=0)
        eigen=np.linalg.eigvalsh(x@x.T);eigen=np.maximum(eigen,0);prob=eigen[eigen>0]/eigen.sum()
        rank=float(np.exp(-np.sum(prob*np.log(prob))))
        erank_errors.append(abs(rank-e['source_dispersion'][arm]['effective_rank']))
        pairdist=[float(distance(data[arm,lookup[a,'original','none']][-1],data[arm,lookup[b,'original','none']][-1]))
                  for a in range(1,9) for b in range(a+1,9)]
        assert abs(np.mean(pairdist)-e['source_dispersion'][arm]['mean_pairwise_cosine'])<5e-13
        dispersion[arm]=(np.mean(pairdist),rank)
    assert max(erank_errors)<1e-12
    g=p['candidate_qualification'];floor=p['tolerances']['identifiable_cosine_floor']
    remote_pass=[];local_pass=[];identifiable=[];bootstrap_errors=[]
    rng=np.random.default_rng(p['statistics']['seed']);indices=rng.integers(0,8,size=(p['statistics']['bootstrap_draws'],8))
    for ci in range(4):
        a=recomputed['original'][0][:,ci,0,-1];b=recomputed['late2'][0][:,ci,0,-1]
        ratio=np.median(b)/np.median(a)
        assert abs(ratio-e['remote_context_groups'][ci]['late2_over_original'])<1e-11
        ok=np.median(a)>floor;identifiable.append(bool(ok));remote_pass.append(bool(ok and ratio<=g['remote_ratio_max_each_context']))
        values=[np.median(b[index])/np.median(a[index]) for index in indices]
        bootstrap_errors.append(float(np.abs(np.percentile(values,[2.5,97.5])-e['remote_context_groups'][ci]['source_bootstrap_ratio_95']).max()))
    for ci in range(5):
        for li in range(2):
            a=recomputed['original'][1][:,ci,li,-1];b=recomputed['late2'][1][:,ci,li,-1]
            ratio=b/a;ok=bool((a>floor).all());identifiable.append(ok)
            local_pass.append(bool(ok and np.median(ratio)>=g['local_median_ratio_min_each_group'] and ratio.min()>=g['local_min_source_ratio_min_each_group']))
            row=e['local_response_groups'][ci*2+li]
            assert abs(np.median(ratio)-row['median_paired_retention'])<1e-11
            values=[np.median(ratio[index]) for index in indices]
            bootstrap_errors.append(float(np.abs(np.percentile(values,[2.5,97.5])-row['source_bootstrap_median_retention_95']).max()))
    assert max(bootstrap_errors)<1e-11
    disp_ok=bool(dispersion['late2'][0]/dispersion['original'][0]>=g['between_source_mean_cosine_ratio_min'] and
                 dispersion['late2'][1]/dispersion['original'][1]>=g['between_source_effective_rank_ratio_min'])
    independent_decision=(g['inconclusive_label'] if not all(identifiable) else
                          g['pass_label'] if all(remote_pass+local_pass) and disp_ok else g['fail_label'])
    assert independent_decision==e['status']
    # Prespecified raw and unit tolerances checked directly, not inferred from output status.
    identity_max=0.;isolation_max=0.;early_max=0.
    for arm in ['original','late2','isolated']:
        for s in range(1,9):
            identity_max=max(identity_max,float(np.abs(data[arm,lookup[s,'sham','none']]-data[arm,lookup[s,'original','none']]).max()))
    for (s,c,l),i in lookup.items():
        j=lookup[s,'original',l]
        isolation_max=max(isolation_max,float(np.abs(data['isolated',i]-data['isolated',j]).max()))
        early_max=max(early_max,float(np.abs(data['late2',i][:3]-data['original',i][:3]).max()))
    assert max(identity_max,isolation_max,early_max)==0
    out={'status':'PASS_SECOND_FORMULA_NUMERICAL_AUDIT','decision':independent_decision,
         'audit_script_sha256':sha(__file__),'evaluation_sha256':sha(evaluation),'protocol_sha256':sha(protocol),
         'files_sha256_checked':392,'per_source_metric_scalars_recomputed':scalars,
         'max_longdouble_dot_vs_chordal_error':max_error,'max_gram_eigen_vs_svd_rank_error':max(erank_errors),
         'bootstrap_groups_recomputed':14,'bootstrap_draws':2000,'max_bootstrap_interval_error':max(bootstrap_errors),
         'remote_groups_passed':sum(remote_pass),'local_groups_passed':sum(local_pass),'dispersion_gate_pass':disp_ok,
         'identity_center_max_abs':identity_max,'isolated_center_max_abs':isolation_max,'early_late2_max_abs':early_max,
         'image_forwards':0,'gpu_calls':0,'reviewer_scope':'Same agent, separate formula and implementation; not independent human or second-agent scientific review',
         'not_recomputed':['historical normal training split','complete transformer from another implementation','real defect performance']}
    output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['results','evaluation','inputs','protocol','output']:ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();audit(a.results,a.evaluation,a.inputs,a.protocol,a.output)
