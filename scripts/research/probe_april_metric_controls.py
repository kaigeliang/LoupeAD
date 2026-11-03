"""Frozen affine, bias-free, row-space and random-subspace diagnostic.

No training. SVD/QR use only the public checkpoint and a fixed seed.
Predict all maps before evaluate reads GT. All cohorts are development.
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def encode(a,p,b):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    sys.path.insert(0,str(a.source))
    import open_clip
    from model import LinearLayer
    assert not a.out.exists();a.out.mkdir()
    for path,digest in p['source_sha256'].items(): assert sha(a.source/path)==digest,path
    assert sha(a.weights/'ViT-L-14-336px.pt')==p['backbone_sha256']
    cp=a.source/'exps/pretrained/mvtec_pretrained.pth';assert sha(cp)==p['adapter_sha256']
    for c in b['cases']+p['references']: assert sha(a.raw/c['image'])==c['image_sha256']
    torch.set_num_threads(4);torch.manual_seed(17);torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic();calls=0;records=[]
    head=LinearLayer(1024,768,4,'ViT-L-14-336').eval()
    head.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['trainable_linearlayer'])
    generator=torch.Generator().manual_seed(p['random_subspace_seed'])
    rowspaces=[];randoms=[];decomp=[]
    for j,fc in enumerate(head.fc):
        w=fc.weight.detach().double();u,s,vh=torch.linalg.svd(w,full_matrices=False)
        r=torch.linalg.qr(torch.randn(1024,768,generator=generator,dtype=torch.float64),mode='reduced').Q.T.contiguous()
        eye=torch.eye(768,dtype=torch.float64)
        orth=max(float((vh@vh.T-eye).abs().max()),float((r@r.T-eye).abs().max()))
        reconstruction=float(((u*s)@vh-w).abs().max())
        assert orth<1e-10 and reconstruction<1e-10 and float(s[-1])>1e-8
        decomp.append(dict(layer=j,orthogonality_max_abs=orth,reconstruction_max_abs=reconstruction,rowspace_sha256=hashlib.sha256(vh.numpy().tobytes()).hexdigest(),random_sha256=hashlib.sha256(r.numpy().tobytes()).hexdigest()))
        rowspaces.append(vh.float().cuda());randoms.append(r.float().cuda())
    head=head.cuda();model,_,preprocess=open_clip.create_model_and_transforms('ViT-L-14-336',518,pretrained='openai',cache_dir=str(a.weights));model=model.cuda().eval()
    def representations(ts):
        raw=[t[:,1:].float()[0] for t in ts]
        with torch.autocast('cuda'):
            affine=[t[0].float() for t in head(list(ts))]
            nobias=[F.linear(t[:,1:],head.fc[j].weight,None)[0].float() for j,t in enumerate(ts)]
        row=[x@v.T for x,v in zip(raw,rowspaces)];random=[x@v.T for x,v in zip(raw,randoms)]
        return [[F.normalize(t,dim=-1) for t in group] for group in [raw,affine,nobias,row,random]]
    with torch.no_grad():
        for cat in sorted({c['category'] for c in b['cases']}):
            refs=[[[] for j in range(4)] for arm in p['arms']]
            for c in p['references']:
                if c['category']!=cat:continue
                x=preprocess(Image.open(a.raw/c['image']).convert('RGB')).unsqueeze(0).cuda()
                with torch.autocast('cuda'):_,ts=model.encode_image(x,[6,12,18,24]);calls+=1
                for k,group in enumerate(representations(ts)):
                    for j,t in enumerate(group):refs[k][j].append(t)
            banks=[[torch.cat(layer) for layer in arm] for arm in refs]
            assert all(len(bank)==5476 for arm in banks for bank in arm)
            for c in b['cases']:
                if c['category']!=cat:continue
                x=preprocess(Image.open(a.raw/c['image']).convert('RGB')).unsqueeze(0).cuda()
                with torch.autocast('cuda'):_,ts=model.encode_image(x,[6,12,18,24]);calls+=1
                maps=[]
                for group,bank in zip(representations(ts),banks):
                    layers=[]
                    for q,ref in zip(group,bank):
                        dist=1-(q@ref.T).max(-1).values
                        layers.append(F.interpolate(dist.reshape(1,1,37,37),size=518,mode='bilinear',align_corners=True))
                    maps.append(F.adaptive_avg_pool2d(torch.stack(layers).sum(0),32)[0,0].cpu().numpy())
                maps=np.stack(maps);assert maps.shape==(5,32,32) and np.isfinite(maps).all()
                name=hashlib.sha256(c['image'].encode()).hexdigest()[:20]+'.npz';np.savez_compressed(a.out/name,maps=maps)
                records.append(dict(image=c['image'],file=name,sha256=sha(a.out/name)))
                assert time.monotonic()-start<=p['runtime_cap_seconds']
                if len(records)%100==0:print(json.dumps(dict(encoded=len(records),calls=calls,seconds=time.monotonic()-start)),flush=True)
            del refs,banks
    assert calls==p['image_forward_cap'] and len(records)==1202
    receipt=dict(status='PREDICTIONS_FROZEN_BEFORE_GT',protocol_sha256=sha(a.protocol),script_sha256=sha(__file__),calls=calls,seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),decomposition=decomp,arms=p['arms'],records=records)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('ENCODING_COMPLETE',flush=True)


def evaluate(a,p,b):
    from sklearn.metrics import average_precision_score,roc_auc_score
    receipt=json.loads((a.out/'receipt.json').read_text());assert receipt['protocol_sha256']==sha(a.protocol)
    assert sha(a.features/'receipt.json')==p['feature_receipt_sha256']
    assert sha(a.matching/'receipt.json')==p['matching_receipt_sha256']
    fr={r['image']:r for r in json.loads((a.features/'receipt.json').read_text())['records']}
    mr={r['image']:r for r in json.loads((a.matching/'receipt.json').read_text())['records']}
    rr={r['image']:r for r in receipt['records']}; rows=[]; arms=p['arms']
    for c in b['cases']:
        f=a.out/rr[c['image']]['file'];assert sha(f)==rr[c['image']]['sha256']
        with np.load(f) as z: maps=list(z['maps'])
        f=a.features/fr[c['image']]['file'];assert sha(f)==fr[c['image']]['sha256']
        with np.load(f) as z: gt=z['gt_fraction'].reshape(32,32)>0
        assert bool(gt.any())==bool(c['label'])
        for arm,v in zip(arms,maps):
            rows.append(dict(image=c['image'],category=c['category'],fold=c['fold'],label=c['label'],persistent_miss=c['persistent_miss'],arm=arm,
                             maximum=float(v.max()),gt_max=float(v[gt].max()) if gt.any() else None,
                             pixel_ap=float(average_precision_score(gt.ravel(),v.ravel())) if gt.any() else None))
    cats=sorted({r['category'] for r in rows});summ=[]
    for cat in cats:
        for arm in arms:
            rs=[r for r in rows if r['category']==cat and r['arm']==arm]
            for fold in range(5):
                normal=sorted(r['maximum'] for r in rs if r['label']==0 and r['fold']!=fold)
                k=min(len(normal),math.ceil((len(normal)+1)*.9));threshold=normal[k-1]
                for r in rs:
                    if r['fold']==fold:
                        r.update(threshold=threshold,calibration_n=len(normal),alert=r['maximum']>threshold,
                                 localized_hit=bool(r['label'] and r['gt_max']>threshold))
            ns=[r for r in rs if not r['label']];ans=[r for r in rs if r['label']];ps=[r for r in rs if r['persistent_miss']]
            summ.append(dict(category=cat,arm=arm,normal_n=len(ns),fp=sum(r['alert'] for r in ns),abnormal_n=len(ans),tp=sum(r['alert'] for r in ans),
                             persistent_n=len(ps),persistent_localized_hits=sum(r['localized_hit'] for r in ps),
                             persistent_median_pixel_ap=float(np.median([r['pixel_ap'] for r in ps])),
                             image_auroc=float(roc_auc_score([r['label'] for r in rs],[r['maximum'] for r in rs]))))
    lookup={(r['image'],r['arm']):r for r in rows};rng=np.random.default_rng(20261102)
    groups=[]
    for cat in cats:
        cs=[c for c in b['cases'] if c['category']==cat]
        def delta(c,key):return int(lookup[c['image'],'rowspace_nn'][key])-int(lookup[c['image'],'random_subspace_nn'][key])
        groups.append((np.array([delta(c,'localized_hit') for c in cs if c['persistent_miss']]),np.array([delta(c,'alert') for c in cs if not c['label']])))
    effect=float(np.mean([x.mean() for x,y in groups]));harm=float(np.mean([y.mean() for x,y in groups]));boot=[]
    for _ in range(p['bootstrap_replicates']):
        boot.append([np.mean([rng.choice(x,len(x),replace=True).mean() for x,y in groups]),np.mean([rng.choice(y,len(y),replace=True).mean() for x,y in groups])])
    ci=np.quantile(np.asarray(boot),[.025,.975],axis=0)
    supported=ci[0,0]>=p['delta_min'] and ci[1,1]<=p['normal_fpr_epsilon']
    status='DIAGNOSTIC_INCREMENT_SUPPORTED' if supported else ('NOT_SUPPORTED' if ci[1,0]<p['delta_min'] else 'INCONCLUSIVE_OR_HARM_NOT_EXCLUDED')
    result=dict(status=status,scope='Development comparator diagnostic, not novel method or baseline replacement; conditional fixed-threshold bootstrap, unknown capture dependence',
                protocol_sha256=sha(a.protocol),prediction_receipt_sha256=sha(a.out/'receipt.json'),
                comparison={'primary':'rowspace_nn minus dimension-matched random_subspace_nn','macro_persistent_localized_recall_difference':effect,'ci95':ci[:,0].tolist(),
                            'macro_normal_fpr_increase':harm,'fpr_ci95':ci[:,1].tolist()},summaries=summ,rows=rows)
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['encode','evaluate'])
    for key in ('protocol','base','source','weights','raw','out','features','matching'):ap.add_argument('--'+key,type=Path,required=key in ('protocol','base','out'))
    a=ap.parse_args();p=json.loads(a.protocol.read_text());assert sha(a.base)==p['base_protocol_sha256'];assert sha(__file__)==p['script_sha256']
    b=json.loads(a.base.read_text());assert len(b['cases'])==1202
    (encode if a.mode=='encode' else evaluate)(a,p,b)
