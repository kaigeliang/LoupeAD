"""Frozen cached-feature diagnostic. Invoke python runner.py protocol.json."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def descriptor(features):
    grid=features.reshape(32,32,384).permute(2,0,1)[None]
    padded=torch.nn.functional.pad(grid,(1,1,1,1),mode='reflect')
    n=torch.nn.functional.unfold(padded,kernel_size=3).reshape(384,9,1024).permute(2,1,0)
    n=n-n.mean(1,keepdim=True)
    gram=n@n.transpose(1,2)
    eig=torch.linalg.eigvalsh(gram).clamp_min(0).flip(-1)
    trace=eig.sum(-1)
    return eig/trace.clamp_min(1e-12)[:,None], trace/9


def main():
    pp = Path(sys.argv[1]); p = json.loads(pp.read_text())
    out = Path(p['output_root']); out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'result.json').exists()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic(); gpu_time = 0.; rows = []; metrics = []
    cats = sorted({r['category'] for r in p['references']})
    assert len(cats) == 6 and len(p['queries']) == 1202
    for cat in cats:
        refs = [r for r in p['references'] if r['category'] == cat]
        assert len(refs) == 4
        bank = []
        for r in refs:
            f = Path(p['reference_root']) / (r['stem'] + '.npz')
            assert sha(f) == r['sha256']
            x = np.load(f)['features']; assert x.shape == (1024,384)
            bank.append(x)
        v = torch.nn.functional.normalize(torch.tensor(np.concatenate(bank),device='cuda'),dim=1)
        desc = [descriptor(v[k*1024:(k+1)*1024]) for k in range(4)]
        refspec=torch.cat([z[0] for z in desc]); refenergy=torch.cat([z[1] for z in desc])
        ri = torch.arange(1024,device='cuda')
        catrows = []
        for rec in [r for r in p['queries'] if r['image'].split('/')[0] == cat]:
            assert rec['image'] not in {r['image'] for r in refs}
            f = Path(p['query_root']) / rec['file']; assert sha(f) == rec['sha256']
            z = np.load(f); gt = z['gt_fraction'].reshape(-1)
            assert z['features'].shape == (1024,384) and gt.shape == (1024,)
            torch.cuda.synchronize(); tick = time.monotonic()
            q = torch.nn.functional.normalize(torch.tensor(z['features'],device='cuda'),dim=1)
            sim = q @ v.T; i1 = sim.argmax(1)
            d1 = 1 - (q * v[i1]).sum(1)
            spec,energy=descriptor(q)
            spectrum=(spec-refspec[i1]).abs().sum(1)
            ediff=(energy-refenergy[i1]).abs()
            assert bool(torch.isfinite(spectrum).all()) and float(spectrum.min())>=0
            a=d1.cpu().numpy(); gap=spectrum.cpu().numpy(); e=ediff.cpu().numpy()
            ix1=i1.cpu().numpy()
            torch.cuda.synchronize(); gpu_time += time.monotonic()-tick
            dest = out/rec['file']; assert not dest.exists()
            np.savez_compressed(dest,distance=a,spectrum=gap,energy_difference=e,index1=ix1,gt_fraction=gt)
            normal = '/Normal/' in rec['image']
            rows.append({'image':rec['image'],'file':rec['file'],'sha256':sha(dest),'normal':normal})
            catrows.append((a,gap,e,gt,normal))
            assert gpu_time <= p['budget']['gpu_seconds_max']
            assert time.monotonic()-start <= p['budget']['wall_seconds_max']
            assert torch.cuda.max_memory_allocated() <= p['budget']['peak_allocated_bytes_max']
        edges = np.quantile(np.concatenate([a for a,g,e,t,n in catrows if n]),np.arange(1,10)/10)
        bins = []
        for b in range(10):
            ys=[]; ds=[]; gs=[]; es=[]; ws=[]; ni=0; ai=0
            for a,g,e,t,n in catrows:
                keep = (np.searchsorted(edges,a,side='right')==b) & (np.ones(1024,dtype=bool) if n else t>0)
                count = int(keep.sum())
                if not count: continue
                ni += int(n); ai += int(not n)
                ys.extend([int(not n)]*count); ds.extend(a[keep]); gs.extend(g[keep]); es.extend(e[keep]); ws.extend([1/count]*count)
            if not ni or not ai: continue
            bins.append({'bin':b,'normal_images':ni,'anomaly_images':ai,'tokens':len(ys),'distance_auc':float(roc_auc_score(ys,ds,sample_weight=ws)),'spectrum_auc':float(roc_auc_score(ys,gs,sample_weight=ws)),'energy_difference_auc':float(roc_auc_score(ys,es,sample_weight=ws))})
        da = float(np.mean([b['distance_auc'] for b in bins])); ga = float(np.mean([b['spectrum_auc'] for b in bins]))
        ea=float(np.mean([b['energy_difference_auc'] for b in bins]))
        metrics.append({'category':cat,'normal_decile_edges':edges.tolist(),'bins':bins,'distance_conditional_auc':da,'spectrum_conditional_auc':ga,'energy_difference_conditional_auc':ea,'pass':bool(ga>=.55 and ga-da>=.02 and ga-ea>=.02)})
        print(json.dumps(metrics[-1]),flush=True)
    passes = sum(m['pass'] for m in metrics)
    result = {'status':'DIAGNOSTIC_ELIGIBLE_NOT_METHOD_GO' if passes>=4 else 'STOP_FIXED_CANDIDATE','protocol_sha256':sha(pp),'runner_sha256':sha(Path(__file__)),'categories':metrics,'pass_count':passes,'records':rows,'encoder_forwards':0,'gpu_seconds_shared':gpu_time,'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'device':torch.cuda.get_device_name()}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','categories')}),flush=True)

if __name__ == '__main__':
    main()
