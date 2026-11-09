"""Qualified normal-only cache builder and episode provider.

Importing this module never loads a backbone, weights or images. Encoding and
training are denied by the current implementation-only contract.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from .data import proxy,patch_labels
from .retrieval import SourceBank,retrieve
from .runtime import ROOT,permission,fresh_output,read,write_new,sha


def cache_key(source,kind='normal',angle=0):
    return hashlib.sha256(f'{source}|{kind}|{angle}'.encode()).hexdigest()[:24]


def require_manifest(manifest):
    if manifest.get('status')!='QUALIFIED_NORMAL_ONLY_SOURCE_AUDIT' or not manifest.get('qualified'):
        raise PermissionError('Auxiliary images are metadata candidates, not qualified training data')
    required=('near_duplicate_group_audit','source_role_audit','current_image_hashes')
    if any(manifest.get('qualification',{}).get(k)!='PASS' for k in required):
        raise PermissionError('Missing source/near-duplicate/current-byte qualification')
    spec=read(ROOT/'research/outputs/retrieval_evidence_design_v1/architecture_protocol.json')
    allowed=set(spec['auxiliary_normal_budget']['classes'])
    rows=manifest['sources']
    if len(rows)!=276 or len({r['source_id'] for r in rows})!=276:
        raise ValueError('Expected276 distinct auxiliary originals')
    for cls in allowed:
        group=[r for r in rows if r['dataset']+'/'+r['class_name']==cls]
        if len(group)!=12 or sum(r['role']=='fit' for r in group)!=9 or sum(r['role']=='proxy_val' for r in group)!=3:
            raise ValueError('Auxiliary role/count mismatch')
    if {r['dataset']+'/'+r['class_name'] for r in rows}!=allowed:
        raise ValueError('Target or unknown class in auxiliary manifest')


class OfficialEncoder:
    def __init__(self,original,device='cpu'):
        permission('encoder')
        original=Path(original)
        snapshots=read(ROOT/'research/course/source_snapshots.json')
        for repo in ('AnomalyDINO','dinov2'):
            for name,digest in snapshots[repo]['files'].items():
                if sha(original/'third_party'/repo/name)!=digest:
                    raise RuntimeError('Official source mismatch: '+name)
        oldspec=read(ROOT/'research/outputs/reference_difference_design_v1/architecture_protocol.json')
        weight=original/'weights/dinov2_vits14_pretrain.pth'
        if sha(weight)!=oldspec['provenance']['weight_expected_sha256']:
            raise RuntimeError('Official weight mismatch')
        sys.path[:0]=[str(original/'third_party/dinov2'),str(original/'third_party/AnomalyDINO')]
        from dinov2.hub.backbones import dinov2_vits14
        from src.backbones import DINOv2Wrapper
        from src.utils import rotate_image
        def local_load(repo,name,*args,**kwargs):
            if (repo,name)!=('facebookresearch/dinov2','dinov2_vits14'):raise ValueError('Unexpected backbone')
            model=dinov2_vits14(pretrained=False)
            model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
            return model.eval().requires_grad_(False)
        with patch('torch.hub.load',local_load):
            self.wrapper=DINOv2Wrapper('dinov2_vits14',device,448,False)
        self.device=device;self.rotate=rotate_image

    @torch.inference_mode()
    def encode(self,tensor,mid=False):
        x=tensor[None].to(self.device)
        if mid:
            layers=self.wrapper.model.get_intermediate_layers(x,n=[5,11],norm=True)
            return tuple(z[0].cpu().numpy() for z in layers)
        return self.wrapper.model.forward_features(x)['x_norm_patchtokens'][0].cpu().numpy()


def encode_auxiliary(manifest_path,original,data_roots,destination,device='cpu',budget=None):
    """Full2622-view preparation, only after a separately authorized source audit."""
    permission('encoder')
    if budget is None:raise PermissionError('Shared authorized workflow budget required')
    manifest=read(manifest_path);require_manifest(manifest)
    out=fresh_output(destination)
    encoder=OfficialEncoder(original,device)
    from PIL import Image
    from scripts.crop_fusion.core import keep_mask,rgb_prepare
    protocol=read(ROOT/'research/course/crop_fusion_v2/protocol.json')
    records=[];views=0
    mean=torch.tensor([.485,.456,.406])[:,None,None]
    std=torch.tensor([.229,.224,.225])[:,None,None]
    def store(row,kind,angle,tensor,grid,labels=None,description=None):
        nonlocal views
        budget.check()
        if views>=3600:raise RuntimeError('Encoder budget exceeded before call')
        budget.before_view();views+=1
        f=encoder.encode(tensor)
        budget.check()
        keep=keep_mask(f,grid,protocol['datasets'][row['dataset']]['query_mask_by_class'][row['class_name']])
        name=cache_key(row['source_id'],kind,angle)+'.npz'
        inp=hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
        np.savez_compressed(out/name,features=f,grid=grid,keep=keep,
                            labels=labels if labels is not None else np.zeros(grid,np.int8),
                            input_sha256=inp,source_id=row['source_id'],kind=kind,angle=angle)
        records.append(dict(source_id=row['source_id'],kind=kind,angle=angle,file=name,
                            sha256=sha(out/name),input_sha256=inp,grid=list(grid),proxy=description))
        return keep
    try:
        for row in manifest['sources']:
            # No fallback path inference or test path discovery.
            p=Path(data_roots[row['dataset']])/row['image']
            if sha(p)!=row['byte_sha256']:raise RuntimeError('Normal source bytes changed')
            rgb=np.asarray(Image.open(p).convert('RGB'))
            if list(rgb.shape[1::-1])!=row['size_wh']:raise RuntimeError('Normal source size changed')
            keep0=None
            for angle in (range(0,360,45) if row['role']=='fit' else (0,)):
                rotated=encoder.rotate(rgb,angle) if angle else rgb
                tensor,grid=encoder.wrapper.prepare_image(rotated)
                keep=store(row,'normal',angle,tensor,tuple(grid))
                if not angle:keep0=keep;t0=tensor;g0=tuple(grid)
            prepared=rgb_prepare(rgb,encoder.wrapper.transform.transforms[0])
            raw=torch.from_numpy(prepared.astype(np.float32).transpose(2,0,1).copy())
            if tuple(raw.shape[1:])!=tuple(t0.shape[1:]) or float(((raw-mean)/std-t0).abs().max())>2e-5:
                raise RuntimeError('Prepared proxy geometry/normalization differs from official')
            kinds=['self_paste','local_erase','sham']+(['scratch'] if row['role']=='proxy_val' else [])
            for kind in kinds:
                edited,mask,description=proxy(prepared,keep0,row['source_id'],kind)
                labels,_=patch_labels(mask,heldout_scratch=kind=='scratch')
                tensor=(torch.from_numpy(edited.astype(np.float32).transpose(2,0,1).copy())-mean)/std
                store(row,kind,0,tensor,g0,labels,description)
        if views!=2622:raise RuntimeError('Auxiliary view count mismatch')
        write_new(out/'features.json',dict(status='AUXILIARY_FEATURES_SEALED',records=records,
                     source_manifest_sha256=sha(manifest_path),views=views))
    except BaseException:
        # Keep the failed attempt; never overwrite or silently resume it.
        write_new(out/'interruption.json',dict(status='STOPPED',views=views,partial_records=records))
        raise
    return out/'features.json'


class FeatureRepository:
    def __init__(self,source_manifest,feature_manifest):
        self.manifest_path=Path(source_manifest);self.manifest=read(source_manifest)
        self.manifest_sha256=sha(source_manifest)
        self.feature_path=Path(feature_manifest);meta=read(feature_manifest)
        if meta['status']!='AUXILIARY_FEATURES_SEALED' or meta['source_manifest_sha256']!=self.manifest_sha256:
            raise ValueError('Feature/source manifest mismatch')
        self.records={(r['source_id'],r['kind'],r['angle']):r for r in meta['records']}
        if len(self.records)!=2622 or len(meta['records'])!=2622:
            raise ValueError('Duplicate/missing feature records')
        self.require_qualified()

    def require_qualified(self):
        require_manifest(self.manifest)

    def load(self,source,kind='normal',angle=0):
        r=self.records[source,kind,angle];path=self.feature_path.parent/r['file']
        if sha(path)!=r['sha256']:raise RuntimeError('Auxiliary feature changed')
        with np.load(path,allow_pickle=False) as z:
            if str(z['source_id'])!=source or str(z['kind'])!=kind or int(z['angle'])!=angle:
                raise ValueError('Feature role mismatch')
            if str(z['input_sha256'])!=r['input_sha256']:raise ValueError('Feature input mismatch')
            return {k:z[k].copy() for k in ('features','grid','keep','labels')}

    @lru_cache(maxsize=9)
    def bank(self,source):
        row=next(r for r in self.manifest['sources'] if r['source_id']==source)
        if row['role']!='fit':raise ValueError('Validation source cannot enter a bank')
        views=[]
        for angle in range(0,360,45):
            z=self.load(source,angle=angle);views.append((angle,z['features'],tuple(z['grid'])))
        return SourceBank(source,views)

    def matches(self,ep,kind):
        q=ep['query'];a=ep['bank_a'];b=ep['bank_b']
        ids=[q['source_id']]+[r['source_id'] for r in a+b]
        if len(set(ids))!=9:raise ValueError('Episode source overlap')
        z=self.load(q['source_id'],kind)
        results=[]
        for rows in (a,b):
            banks=[self.bank(r['source_id']) for r in rows]
            results.append(retrieve(z['features'],tuple(z['grid']),z['keep'],banks))
        return tuple(results)

    def labels(self,row,kind):
        return self.load(row['source_id'],kind)['labels']

    def positive_support_count(self):
        counts={}
        for row in self.manifest['sources']:
            if row['role']!='fit':continue
            count=0
            for kind in ('self_paste','local_erase'):
                z=self.load(row['source_id'],kind)
                count+=int(((z['labels']==1)&z['keep']).sum())
            counts[row['source_id']]=count
        return counts
