"""Frozen projection-vs-readout diagnostic derived from APRIL transfer probe. No training.

Encode saves predictions before evaluate opens GT feature caches.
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
    from prompt_ensemble import encode_text_with_prompt_ensemble
    assert not a.out.exists(); a.out.mkdir()
    for path,digest in p['source_sha256'].items(): assert sha(a.source/path)==digest,path
    assert sha(a.weights/'ViT-L-14-336px.pt')==p['backbone_sha256']
    cp=a.source/'exps/pretrained/mvtec_pretrained.pth'; assert sha(cp)==p['adapter_sha256']
    for c in b['cases']+p['references']: assert sha(a.raw/c['image'])==c['image_sha256']
    torch.set_num_threads(4); torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    model,_,preprocess=open_clip.create_model_and_transforms('ViT-L-14-336',518,pretrained='openai',cache_dir=str(a.weights))
    model=model.cuda().eval(); head=LinearLayer(1024,768,4,'ViT-L-14-336').cuda().eval()
    head.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['trainable_linearlayer'])
    start=time.monotonic(); records=[]; calls=0
    with torch.no_grad():
        for cat in sorted({c['category'] for c in b['cases']}):
            text=encode_text_with_prompt_ensemble(model,[cat],open_clip.get_tokenizer('ViT-L-14-336'),'cuda')[cat].unsqueeze(0)
            ref=[[] for _ in range(4)]; pref=[[] for _ in range(4)]
            for c in p['references']:
                if c['category']!=cat: continue
                x=preprocess(Image.open(a.raw/c['image']).convert('RGB')).unsqueeze(0).cuda()
                with torch.autocast('cuda'): _,ts=model.encode_image(x,[6,12,18,24]);calls+=1
                for j,t in enumerate(ts): ref[j].append(F.normalize(t[:,1:].float(),dim=-1)[0])
                with torch.autocast('cuda'): pts=head(list(ts))
                for j,t in enumerate(pts): pref[j].append(F.normalize(t.float(),dim=-1)[0])
            pbank=[torch.cat(r) for r in pref]
            bank=[torch.cat(r) for r in ref]; assert all(len(r)==5476 for r in bank)
            for c in b['cases']:
                if c['category']!=cat: continue
                x=preprocess(Image.open(a.raw/c['image']).convert('RGB')).unsqueeze(0).cuda()
                with torch.autocast('cuda'):
                    glob,ts=model.encode_image(x,[6,12,18,24]);calls+=1
                    glob=F.normalize(glob,dim=-1)
                    global_score=float((100*glob@text[0]).softmax(-1)[0,1])
                nn=[]
                for j,t in enumerate(ts):
                    q=F.normalize(t[:,1:].float(),dim=-1)[0]
                    dist=1-(q@bank[j].T).max(-1).values
                    nn.append(F.interpolate(dist.reshape(1,1,37,37),size=518,mode='bilinear',align_corners=True))
                nnmap=torch.stack(nn).sum(0)
                with torch.autocast('cuda'):
                    pts=head(list(ts)); layers=[]
                    for t in pts:
                        t=F.normalize(t,dim=-1); logits=100*t@text
                        logits=F.interpolate(logits.permute(0,2,1).reshape(1,2,37,37),size=518,mode='bilinear',align_corners=True)
                        layers.append(logits.softmax(1)[:,1].cpu().numpy())
                pnn=[]
                for j,t in enumerate(pts):
                    q=F.normalize(t.float(),dim=-1)[0]
                    dist=1-(q@pbank[j].T).max(-1).values
                    pnn.append(F.interpolate(dist.reshape(1,1,37,37),size=518,mode='bilinear',align_corners=True))
                pnnmap=torch.stack(pnn).sum(0)
                # Preserve upstream numpy accumulation precision explicitly.
                native=np.sum(layers,axis=0)
                rounding=float(np.max(np.abs(native.astype(np.float32)-np.sum([v.astype(np.float32) for v in layers],axis=0))))
                assert rounding<=p['precision_difference_cap']
                learned=torch.from_numpy(native.astype(np.float32)).unsqueeze(1)
                maps=np.stack([F.adaptive_avg_pool2d(learned,32)[0,0].numpy(),F.adaptive_avg_pool2d(nnmap,32)[0,0].cpu().numpy(),F.adaptive_avg_pool2d(pnnmap,32)[0,0].cpu().numpy()])
                assert maps.shape==(3,32,32) and np.isfinite(maps).all()
                name=hashlib.sha256(c['image'].encode()).hexdigest()[:20]+'.npz'
                np.savez_compressed(a.out/name,maps=maps)
                records.append(dict(image=c['image'],file=name,sha256=sha(a.out/name),global_score=global_score,rounding_max_abs=rounding))
                assert time.monotonic()-start<=p['runtime_cap_seconds']
                if len(records)%50==0: print(json.dumps({'encoded':len(records),'calls':calls,'seconds':time.monotonic()-start}),flush=True)
            del bank,ref,pbank,pref
    assert time.monotonic()-start<=p['runtime_cap_seconds']
    assert calls==p['image_forward_cap'] and len(records)==1202
    receipt=dict(status='PREDICTIONS_FROZEN_BEFORE_GT',protocol_sha256=sha(a.protocol),script_sha256=sha(__file__),
                 calls=calls,seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                 precision='official autocast head with native numpy sum; raw and projected CLIP NN fp32 without TF32',records=records)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('ENCODING_COMPLETE',flush=True)


def evaluate(a,p,b):
    from sklearn.metrics import average_precision_score,roc_auc_score
    receipt=json.loads((a.out/'receipt.json').read_text());assert receipt['protocol_sha256']==sha(a.protocol)
    assert sha(a.features/'receipt.json')==p['feature_receipt_sha256']
    assert sha(a.matching/'receipt.json')==p['matching_receipt_sha256']
    fr={r['image']:r for r in json.loads((a.features/'receipt.json').read_text())['records']}
    mr={r['image']:r for r in json.loads((a.matching/'receipt.json').read_text())['records']}
    rr={r['image']:r for r in receipt['records']}; rows=[]; arms=['april_learned','clip_nn_k4','projected_nn_k4']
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
        def delta(c,key):return int(lookup[c['image'],'projected_nn_k4'][key])-int(lookup[c['image'],'clip_nn_k4'][key])
        groups.append((np.array([delta(c,'localized_hit') for c in cs if c['persistent_miss']]),np.array([delta(c,'alert') for c in cs if not c['label']])))
    effect=float(np.mean([x.mean() for x,y in groups]));harm=float(np.mean([y.mean() for x,y in groups]));boot=[]
    for _ in range(p['bootstrap_replicates']):
        boot.append([np.mean([rng.choice(x,len(x),replace=True).mean() for x,y in groups]),np.mean([rng.choice(y,len(y),replace=True).mean() for x,y in groups])])
    ci=np.quantile(np.asarray(boot),[.025,.975],axis=0)
    supported=ci[0,0]>=p['delta_min'] and ci[1,1]<=p['normal_fpr_epsilon']
    status='DIAGNOSTIC_INCREMENT_SUPPORTED' if supported else ('NOT_SUPPORTED' if ci[1,0]<p['delta_min'] else 'INCONCLUSIVE_OR_HARM_NOT_EXCLUDED')
    result=dict(status=status,scope='Development comparator diagnostic, not novel method or baseline replacement; conditional fixed-threshold bootstrap, unknown capture dependence',
                protocol_sha256=sha(a.protocol),prediction_receipt_sha256=sha(a.out/'receipt.json'),
                comparison={'primary':'projected_nn_k4 minus raw clip_nn_k4','macro_persistent_localized_recall_difference':effect,'ci95':ci[:,0].tolist(),
                            'macro_normal_fpr_increase':harm,'fpr_ci95':ci[:,1].tolist()},summaries=summ,rows=rows)
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['encode','evaluate'])
    for key in ('protocol','base','source','weights','raw','out','features','matching'):ap.add_argument('--'+key,type=Path,required=key in ('protocol','base','out'))
    a=ap.parse_args();p=json.loads(a.protocol.read_text());assert sha(a.base)==p['base_protocol_sha256'];assert sha(__file__)==p['script_sha256']
    b=json.loads(a.base.read_text());assert len(b['cases'])==1202
    (encode if a.mode=='encode' else evaluate)(a,p,b)
