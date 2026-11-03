"""Frozen two-normal-image APRIL-GAN execution qualification, not evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    for key in ('protocol','source','weights','raw','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args(); p=json.loads(a.protocol.read_text())
    assert not a.out.exists()
    assert sha(__file__)==p['script_sha256']
    for path,digest in p['source_sha256'].items(): assert sha(a.source/path)==digest,path
    assert sha(a.weights/'ViT-L-14-336px.pt')==p['backbone_sha256']
    checkpoint=a.source/'exps/pretrained/mvtec_pretrained.pth'
    assert sha(checkpoint)==p['adapter_sha256']
    for case in p['cases']: assert sha(a.raw/case['image'])==case['image_sha256']
    a.out.mkdir(); start=time.monotonic()
    sys.path.insert(0,str(a.source))
    import numpy as np
    import torch
    from PIL import Image
    import open_clip
    from model import LinearLayer
    from prompt_ensemble import encode_text_with_prompt_ensemble
    torch.set_num_threads(4); torch.manual_seed(17)
    model,_,preprocess=open_clip.create_model_and_transforms(
        'ViT-L-14-336',518,pretrained='openai',cache_dir=str(a.weights))
    model=model.cuda().eval()
    head=LinearLayer(1024,768,4,'ViT-L-14-336').cuda().eval()
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    head.load_state_dict(state['trainable_linearlayer'],strict=True)
    with torch.no_grad():
        prompts=encode_text_with_prompt_ensemble(model,['macaroni1'],open_clip.get_tokenizer('ViT-L-14-336'),'cuda')
    text=prompts['macaroni1'].unsqueeze(0)
    rows=[]; arrays={}; calls=0
    for i,case in enumerate(p['cases']):
        image=preprocess(Image.open(a.raw/case['image']).convert('RGB')).unsqueeze(0).cuda()
        repeats=[]
        for rep in range(2):
            with torch.no_grad(),torch.autocast('cuda'):
                glob,tokens=model.encode_image(image,[6,12,18,24]); calls+=1
                shapes=[list(t.shape) for t in tokens]
                assert shapes==[[1,1370,1024]]*4,shapes
                glob=glob/glob.norm(dim=-1,keepdim=True)
                image_score=(100*glob@text[0]).softmax(-1)[0,1]
                tokens=head(tokens); maps=[]
                for t in tokens:
                    t=t/t.norm(dim=-1,keepdim=True)
                    logits=100*t@text
                    logits=torch.nn.functional.interpolate(logits.permute(0,2,1).reshape(1,2,37,37),size=518,mode='bilinear',align_corners=True)
                    maps.append(logits.softmax(1)[:,1].float().cpu().numpy())
                amap=np.sum(maps,axis=0)
            assert np.isfinite(amap).all() and amap.min()>=0 and amap.max()<=4
            repeats.append((float(image_score),amap))
        error=float(np.max(np.abs(repeats[0][1]-repeats[1][1])))
        assert error<=p['repeat_tolerance']
        assert abs(repeats[0][0]-repeats[1][0])<=p['repeat_tolerance']
        arrays[str(i)]=repeats[0][1]
        rows.append(dict(image=case['image'],image_sha256=case['image_sha256'],token_shapes=shapes,
                         image_score=repeats[0][0],map_min=float(repeats[0][1].min()),map_max=float(repeats[0][1].max()),repeat_error=error))
    np.savez_compressed(a.out/'maps.npz',**arrays)
    result=dict(status='NORMAL_INTERFACE_SMOKE_PASS_NOT_DETECTION_RESULT',protocol_sha256=sha(a.protocol),
                script_sha256=sha(__file__),image_encoder_calls=calls,text_categories=1,rows=rows,
                map_sha256=sha(a.out/'maps.npz'),seconds=time.monotonic()-start,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),torch_version=torch.__version__,
                preprocess=str(preprocess),device=torch.cuda.get_device_name(),precision='fp32 weights, CUDA autocast image path; author text encoder fp32',
                scope='Official source model and head, image-score/pixel-map formulas replayed; no GT, no thresholds, no learned-method or novelty claim.')
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__': main()
