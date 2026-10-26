"""Score the frozen 10 arms from authenticated cached maps, CPU only, no GT.

Usage: --root CACHE --bundle FROZEN_BUNDLE --output NEW_DIRECTORY.
The execution supplement pins all code and calibration before any prediction.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import signal
import sys
import time
import numpy as np
import region_scan as r
from preflight_region_scan import sha, read, write, authenticate_group, peak_rss


def run(root, bundle, out):
    started = time.monotonic(); e = read(bundle/'execution.json'); p = read(bundle/'protocol.json')
    r.require(not out.exists() and not out.resolve().is_relative_to(root.resolve()), 'new output outside source required')
    r.require(e['authorized'] and e['device']=='cpu' and e['threads']==1 and not e['gpu'], 'CPU authorization')
    r.require(sha(bundle/'protocol.json')==e['protocol_sha256'], 'protocol identity')
    for name,h in e['source_sha256'].items():
        r.require(sha(Path(__file__).with_name(name))==h, 'execution source identity '+name)
    for name,h in e['preflight_sha256'].items():
        r.require(sha(bundle/name)==h, 'calibration identity '+name)
    for name,h in p['inputs']['pins'].items():
        r.require(sha(root/name)==h, 'root provenance '+name)
    out.mkdir(parents=True)
    def guard(*unused):
        r.require(time.monotonic()-started < e['max_wall_seconds'], 'wall budget exceeded')
        r.require(peak_rss() <= e['max_rss_bytes'], 'RSS budget exceeded')
    signal.signal(signal.SIGALRM, lambda *args: (_ for _ in ()).throw(TimeoutError('CPU wall budget')))
    signal.alarm(e['max_wall_seconds'])
    completed=[]; count=0; maxerr=0.; oracles=[]
    try:
        parent=read(root/'score_receipt.json'); manifest=read(root/'assets/manifest.json')
        cal=read(bundle/'normal_calibration.json'); perm=np.load(bundle/'permutation.npy',allow_pickle=False)
        r.require(np.array_equal(perm,r.permutation()), 'fixed permutation')
        r.require(set(parent['groups'])==set(cal)=={f'{c}_s{s}' for c in p['scope']['classes'] for s in p['scope']['seeds']},'group scope')
        for name,h in parent['source_sha256'].items():
            r.require(sha(root/name)==h,'original source '+name)
        with gzip.open(out/'predictions.jsonl.gz','xt') as output:
            for cls in p['scope']['classes']:
                for seed in p['scope']['seeds']:
                    name=f'{cls}_s{seed}'; t=time.monotonic(); g=cal[name]
                    raw,lookup,old,parameters,checked=authenticate_group(root,name,parent,p,manifest,guard)
                    r.require(checked==g['cache'], 'preflight/cache binding')
                    offset=raw.offset; raw._mmap.close(); del raw
                    thresholds=dict(g['thresholds'])
                    # Original baseline threshold is preserved bit-for-bit.
                    thresholds['HF']=parameters['arms']['HiFusion']['threshold']
                    with open(root/'groups'/name/'rawmaps.npy','rb') as source:
                        for condition in p['scope']['conditions']:
                            ids=sorted(manifest['classes'][cls]['test'])
                            for image in ids:
                                guard(); i=lookup['test',condition,image]
                                source.seek(offset+i*3*448*448*4)
                                raw=np.fromfile(source,dtype=np.float32,count=3*448*448).reshape(3,448,448)
                                hf,hf_score=r.hf_map_and_score(raw,parameters)
                                err=abs(hf_score-old[i]['scores']['HiFusion']);maxerr=max(maxerr,err)
                                r.require(np.isclose(hf_score,old[i]['scores']['HiFusion'],atol=2e-5,rtol=2e-5),'HF score replay')
                                r.require((hf_score>thresholds['HF'])==(old[i]['scores']['HiFusion']>thresholds['HF']),'HF decision replay')
                                desc=r.describe(hf,perm); scores,witness=r.score_readouts(desc,g['fit'],hf_score)
                                decisions={a:scores[a]>thresholds[a] for a in r.ARMS}
                                pv={a:r.conformal_p(scores[a],[v[a] for v in g['calibration_scores']]) for a in r.ARMS}
                                r.require(all(decisions[a]==(pv[a]<=.05) for a in r.ARMS),'p/rank decision parity')
                                # Deterministic direct witness checks, no GT; all scales on every image.
                                direct=[]
                                for values,boxes,layout in ((desc['region'],desc['boxes'],hf),
                                    (desc['shuffled'],desc['shuffled_boxes'],hf.ravel()[perm].reshape(448,448))):
                                    for v,(y,x,y1,x1) in zip(values,boxes):
                                        d=abs(v-float(layout[y:y1,x:x1].mean(dtype=np.float64)))
                                        r.require(d <= 2e-10*max(1.,float(hf.max())), 'direct witness check')
                                        direct.append(d)
                                r.require(desc['region'][0]==desc['shuffled'][0]==desc['multitop'][0], 'multiset maximum')
                                r.require(np.all(np.array(desc['region'])<=np.array(desc['multitop'])+2e-10*max(1.,float(hf.max()))),'region/top bound')
                                rec=dict(class_name=cls,seed=seed,condition=condition,image=image,raw_index=i,
                                    scores=scores,decisions=decisions,p_values=pv,witness=witness,
                                    HF_payload_sha256=hashlib.sha256(hf.tobytes()).hexdigest(),**desc)
                                output.write(json.dumps(rec,allow_nan=False,separators=(',',':'))+'\n');count+=1
                                oracles.append(max(direct))
                    completed.append(name)
                    print(json.dumps(dict(group=name,observations=count,seconds=time.monotonic()-t)),flush=True)
        r.require(count==11520,'incomplete predictions');guard()
        r.require(not any(k in sys.modules for k in ('torch','cupy')), 'GPU library imported')
        write(out/'receipt.json',dict(status='ALL_TEST_SCORES_SEALED',execution_sha256=sha(bundle/'execution.json'),
            protocol_sha256=e['protocol_sha256'],source_sha256=e['source_sha256'],observations=count,arm_scores=count*10,
            reused_normal_scores=18000,completed_groups=completed,HF_max_score_error=maxerr,
            direct_witness_checks=count*10,max_direct_witness_error=max(oracles),GT_read=False,
            GPU_calls=0,encoder_calls=0,threads=1,peak_rss_bytes=peak_rss(),seconds=time.monotonic()-started,
            environment=dict(host=platform.node(),python=platform.python_version(),numpy=np.__version__),
            artifacts={'predictions.jsonl.gz':sha(out/'predictions.jsonl.gz')}))
    except BaseException as exc:
        write(out/'failure.json',dict(status='FAILED_NO_AUTOMATIC_RETRY',error=repr(exc),observations=count,completed_groups=completed))
        raise
    finally:signal.alarm(0)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('root','bundle','output'):a.add_argument('--'+name,type=Path,required=True)
    x=a.parse_args();run(x.root,x.bundle,x.output)
