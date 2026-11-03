"""Frozen cached-feature diagnostic. Invoke python runner.py protocol.json."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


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
        bi = torch.arange(4096,device='cuda')[None,:]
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
            mask = ((bi//1024)==(i1[:,None]//1024)) & ((bi%1024//32-i1[:,None]%1024//32).abs()<=1) & ((bi%32-i1[:,None]%32).abs()<=1)
            sim.masked_fill_(mask,-torch.inf); i2 = sim.argmax(1)
            d2 = 1 - (q * v[i2]).sum(1)
            assert float((d1-d2).max()) <= 2e-6
            assert not bool(mask[ri,i2].any())
            a = d1.cpu().numpy(); gap = (d2-d1).cpu().numpy()
            ix1 = i1.cpu().numpy(); ix2 = i2.cpu().numpy()
            torch.cuda.synchronize(); gpu_time += time.monotonic()-tick
            dest = out/rec['file']; assert not dest.exists()
            np.savez_compressed(dest,distance=a,gap=gap,index1=ix1,index2=ix2,gt_fraction=gt)
            normal = '/Normal/' in rec['image']
            rows.append({'image':rec['image'],'file':rec['file'],'sha256':sha(dest),'normal':normal})
            catrows.append((a,gap,gt,normal))
            assert gpu_time <= p['budget']['gpu_seconds_max']
            assert time.monotonic()-start <= p['budget']['wall_seconds_max']
            assert torch.cuda.max_memory_allocated() <= p['budget']['peak_allocated_bytes_max']
        edges = np.quantile(np.concatenate([a for a,g,t,n in catrows if n]),np.arange(1,10)/10)
        bins = []
        for b in range(10):
            ys=[]; ds=[]; gs=[]; ws=[]; ni=0; ai=0
            for a,g,t,n in catrows:
                keep = (np.searchsorted(edges,a,side='right')==b) & (np.ones(1024,dtype=bool) if n else t>0)
                count = int(keep.sum())
                if not count: continue
                ni += int(n); ai += int(not n)
                ys.extend([int(not n)]*count); ds.extend(a[keep]); gs.extend(-g[keep]); ws.extend([1/count]*count)
            if not ni or not ai: continue
            bins.append({'bin':b,'normal_images':ni,'anomaly_images':ai,'tokens':len(ys),'distance_auc':float(roc_auc_score(ys,ds,sample_weight=ws)),'negative_gap_auc':float(roc_auc_score(ys,gs,sample_weight=ws))})
        da = float(np.mean([b['distance_auc'] for b in bins])); ga = float(np.mean([b['negative_gap_auc'] for b in bins]))
        metrics.append({'category':cat,'normal_decile_edges':edges.tolist(),'bins':bins,'distance_conditional_auc':da,'negative_gap_conditional_auc':ga,'pass':bool(ga>=.55 and ga-da>=.02)})
        print(json.dumps(metrics[-1]),flush=True)
    passes = sum(m['pass'] for m in metrics)
    result = {'status':'DIAGNOSTIC_ELIGIBLE_NOT_METHOD_GO' if passes>=4 else 'STOP_FIXED_CANDIDATE','protocol_sha256':sha(pp),'runner_sha256':sha(Path(__file__)),'categories':metrics,'pass_count':passes,'records':rows,'encoder_forwards':0,'gpu_seconds_shared':gpu_time,'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'device':torch.cuda.get_device_name()}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','categories')}),flush=True)

if __name__ == '__main__':
    main()
