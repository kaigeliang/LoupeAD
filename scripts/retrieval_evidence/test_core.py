"""Meaningful synthetic CPU regressions for retrieval, information and role guards."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='6'

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from .core import ARMS,Evidence,EvidenceHead,corrected_grid,paired_loss
from .retrieval import SourceBank,retrieve,windows
from .data import episode,proxy,patch_labels,sampled_cells
from .evaluation import scoring_support,paired_decisions
from .runtime import configure_cpu,permission

LIMITER=configure_cpu()


def evidence(n=2):
    torch.manual_seed(321)
    q=F.normalize(torch.randn(n,9,384),dim=-1)
    r=F.normalize(torch.randn(n,4,4,9,384),dim=-1)
    return Evidence(q,torch.ones(n,9,dtype=torch.bool),r,torch.ones(n,4,4,9,dtype=torch.bool),
                    torch.rand(n,4,4),torch.rand(n,dtype=torch.float64))


def nonidentity(arm='full'):
    torch.manual_seed(23);m=EvidenceHead(arm).eval()
    torch.nn.init.normal_(m.decoder.output[-1].weight,std=.1)
    return m


class EvidenceTests(unittest.TestCase):
    def test_identity_all_arms_and_correction_precision(self):
        e=evidence()
        for arm in ARMS:
            m=EvidenceHead(arm).eval()
            z=m(replace(e,shuffled=arm=='shuffled_reference'))
            torch.testing.assert_close(z,torch.zeros_like(z),rtol=0,atol=0)
        base=torch.tensor([[0.,1/3],[.15,1.]],dtype=torch.float64)
        keep=torch.tensor([[True,True],[False,True]])
        torch.testing.assert_close(corrected_grid(base,torch.zeros_like(base),keep),
                                   torch.where(keep,base,0),rtol=0,atol=0)
        lo=corrected_grid(base,torch.full_like(base,-100),keep)
        hi=corrected_grid(base,torch.full_like(base,100),keep)
        self.assertAlmostEqual(float(lo[0,1]/base[0,1]),np.exp(-1),places=12)
        self.assertAlmostEqual(float(hi[0,1]/base[0,1]),np.exp(1),places=12)

    def test_query_only_reference_and_boundary_information_erased(self):
        e=evidence();m=nonidentity('query_only');a=m(e)
        rv=e.reference_valid.clone();rv[:,:,:,0:4]=False
        moved=replace(e,reference=torch.randn_like(e.reference)*10,
                      reference_valid=rv,distances=e.distances+5,base=e.base+20)
        torch.testing.assert_close(a,m(moved),rtol=0,atol=0)
        q=e.query.clone();q[:,0]+=1
        self.assertGreater(float((a-m(replace(e,query=q))).abs().max()),1e-7)

    def test_reference_only_query_and_distance_erased(self):
        e=evidence();m=nonidentity('retrieved_reference_only')
        qv=e.query_valid.clone();qv[:,0:4]=False
        moved=replace(e,query=torch.randn_like(e.query)*7,query_valid=qv,
                      distances=e.distances+2,base=e.base+4)
        torch.testing.assert_close(m(e),m(moved),rtol=0,atol=0)

    def test_distance_only_feature_and_boundary_information_erased(self):
        e=evidence();m=nonidentity('distance_only')
        qv=e.query_valid.clone();qv[:,0:4]=False
        rv=e.reference_valid.clone();rv[:,:,:,5:]=False
        moved=replace(e,query=e.query*5,reference=e.reference*7,
                      query_valid=qv,reference_valid=rv)
        torch.testing.assert_close(m(e),m(moved),rtol=0,atol=0)

    def test_distance_only_explicit_float64_base_scalar(self):
        e=evidence();m=nonidentity('distance_only')
        a=m(e)
        self.assertEqual(a.dtype,torch.float32)
        self.assertGreater(float((a-m(replace(e,base=e.base+2))).abs().max()),1e-8)

    def test_each_noncentral_query_neighbor_reaches_output(self):
        e=evidence();m=nonidentity();base=m(e)
        for cell in (0,1,2,3,5,6,7,8):
            q=e.query.clone();q[:,cell]=F.normalize(q[:,cell]+.5,dim=-1)
            self.assertGreater(float((base-m(replace(e,query=q))).abs().max()),1e-8)

    def test_source_permutation_and_input_detachment(self):
        e=evidence();m=nonidentity();p=[2,0,3,1]
        other=replace(e,reference=e.reference[:,p],reference_valid=e.reference_valid[:,p],distances=e.distances[:,p])
        torch.testing.assert_close(m(e),m(other),atol=2e-6,rtol=0)
        e.query.requires_grad_(True);e.reference.requires_grad_(True)
        m(e).sum().backward()
        self.assertIsNone(e.query.grad);self.assertIsNone(e.reference.grad)
        self.assertGreater(float(m.projection.weight.grad.abs().sum()),0)

    def test_invalid_data_and_permutation_provenance_rejected(self):
        e=evidence()
        for broken in (replace(e,reference=e.reference[:,:3]),
                       replace(e,distances=e.distances*float('nan')),
                       replace(e,query_valid=torch.zeros_like(e.query_valid))):
            with self.assertRaises(ValueError):EvidenceHead()(broken)
        with self.assertRaises(ValueError):EvidenceHead('shuffled_reference')(e)
        with self.assertRaises(ValueError):EvidenceHead()(replace(e,shuffled=True))

    def test_no_pair_removes_only_probability_regularizer(self):
        a=torch.tensor([-.5,.6,2.],requires_grad=True);b=torch.tensor([.8,-.2,1.])
        y=torch.tensor([0.,1.,1.])
        full,p=paired_loss(a,b,y);plain,_=paired_loss(a,b,y,'no_pair')
        torch.testing.assert_close(full-plain,.1*p['pair'])
        full.backward();self.assertTrue(bool(torch.isfinite(a.grad).all()))


class RetrievalAndRolesTests(unittest.TestCase):
    def test_global_matching_rectangular_geometry_tie_and_no_reference_keep(self):
        q=np.zeros((6,384),np.float32);q[np.arange(6),np.arange(6)]=1
        r=np.roll(q,1,axis=0)
        banks=[SourceBank(str(j),[(a,r,(2,3)) for a in range(0,360,45)]) for j in range(4)]
        keep=np.array([[True,False,True],[True,True,True]])
        m=retrieve(q,(2,3),keep,banks)
        np.testing.assert_array_equal(m.base,np.zeros((2,3)))
        np.testing.assert_array_equal(m.ids[0,0],[1,7,13,19])
        # Pure positional matching would fail: the exactNN is deliberately elsewhere.
        self.assertNotEqual(int(m.ids[0,0,0]),int(m.cells[0]))
        full=m.evidence(np.arange(len(m.cells)))
        shuffled=m.evidence(np.arange(len(m.cells)),shuffled=True)
        np.testing.assert_array_equal(full.distances.numpy(),shuffled.distances.numpy())
        self.assertTrue(shuffled.shuffled)
        half=(len(m.cells)*4)//2
        np.testing.assert_array_equal(shuffled.reference[:,0].reshape(-1,9,384).numpy(),
                    np.roll(full.reference[:,0].reshape(-1,9,384).numpy(),-half,axis=0))

    def test_window_padding_has_no_wraparound(self):
        x=np.repeat(np.arange(6,dtype=np.float32)[:,None],384,1)
        w,v=windows(x,(2,3),np.array([0,5]))
        np.testing.assert_array_equal(v[0],[0,0,0,0,1,1,0,1,1])
        np.testing.assert_array_equal(w[0,[4,5,7,8],0],[0,1,3,4])
        self.assertTrue((w[~v]==0).all())

    def test_episode_original_source_exclusion_and_val_query_only(self):
        rows=[dict(dataset='toy',class_name='item',source_id=f'source{i}',
                   role='fit' if i<9 else 'proxy_val') for i in range(12)]
        for val in (False,True):
            for step in range(30):
                e=episode(rows,step,val)
                ids=[r['source_id'] for r in [e['query']]+e['bank_a']+e['bank_b']]
                self.assertEqual(len(set(ids)),9)
                self.assertTrue(all(r['role']=='fit' for r in e['bank_a']+e['bank_b']))
                self.assertEqual(e['query']['role'],'proxy_val' if val else 'fit')

    def test_proxies_support_masks_determinism_and_empty_footprint(self):
        rgb=np.random.default_rng(10).random((84,112,3),dtype=np.float32)
        keep=np.ones((6,8),bool)
        for kind in ('self_paste','local_erase','scratch','sham'):
            x,mask,r=proxy(rgb,keep,'source',kind)
            x2,m2,r2=proxy(rgb,keep,'source',kind)
            np.testing.assert_array_equal(x,x2);np.testing.assert_array_equal(mask,m2)
            labels,_=patch_labels(mask,kind=='scratch')
            if kind!='sham':
                self.assertFalse((np.any(x!=rgb,axis=-1)&~mask).any())
                self.assertTrue((labels==1).any())
            else:self.assertFalse(mask.any());self.assertTrue(np.any(x!=rgb))
            self.assertTrue(r['supported'])
        _,mask,r=proxy(rgb,np.zeros_like(keep),'source','self_paste')
        self.assertFalse(r['supported']);self.assertFalse(mask.any())

    def test_hardnormal_uses_symmetric_banks_and_kept_cells(self):
        a=np.arange(20.).reshape(4,5);b=a[::-1].copy();keep=np.ones((4,5),bool)
        keep[0,0]=False;labels=np.zeros((4,5),np.int8);labels[2,2]=1
        x,y=sampled_cells(a,b,keep,labels,keep,2)
        x2,y2=sampled_cells(b,a,keep,labels,keep,2)
        np.testing.assert_array_equal(x,x2);np.testing.assert_array_equal(y,y2)
        self.assertFalse((x==0).any());self.assertTrue((y==12).all())

    def test_GT_support_fractional_cell_mapping_and_ties(self):
        score=np.ones((2,3));keep=np.ones((2,3),bool)
        gt=np.zeros((5,7),bool);gt[2,2]=True
        # Nativecell0 reaches x<7/3,y<2.5, so thispixel haspositivearea overlap.
        r=scoring_support(score,keep,gt)
        self.assertEqual(r['topk_cells'],[0]);self.assertTrue(r['supported'])
        keep[0,0]=False;self.assertFalse(scoring_support(score,keep,gt)['supported'])
        self.assertFalse(scoring_support(np.zeros_like(score),np.ones_like(keep),gt)['supported'])

    def test_nonGT_rescue_cannot_offset_lost_anomaly(self):
        a=[dict(dataset='toy',class_name='c',image=str(i),label=1,pred=int(i==0)) for i in range(2)]
        b=[{**r,'pred':1-r['pred'],'gt_supported':False} for r in a]
        result=paired_decisions(a,b)
        self.assertFalse(result['GT_protection']);self.assertTrue(result['per_class_FN_protection'])
        b[1]['gt_supported']=True;self.assertTrue(paired_decisions(a,b)['GT_protection'])

    def test_training_and_encoder_denied_before_side_effects(self):
        from .training import train_heads
        from .features import OfficialEncoder,require_manifest
        with self.assertRaises(PermissionError):permission('training')
        with self.assertRaises(PermissionError):OfficialEncoder('/not/a/model')
        with self.assertRaises(PermissionError):require_manifest({'status':'METADATA_CANDIDATE_NOT_IMAGE_QUALIFIED'})
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'must_not_exist'
            with self.assertRaises(PermissionError):train_heads(None,out)
            self.assertFalse(out.exists())

    def test_zero_positive_preflight_stops_before_optimizer_or_output(self):
        from unittest.mock import patch
        from .training import train_heads
        class EmptyProvider:
            def require_qualified(self):pass
            def positive_support_count(self):return {'synthetic_normal_source':0}
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'must_not_exist'
            with patch('scripts.retrieval_evidence.training.permission',return_value={'permissions':{}}), \
                 patch('torch.optim.AdamW') as optimizer:
                with self.assertRaisesRegex(RuntimeError,'Zero usable positive'):
                    train_heads(EmptyProvider(),out,budget=object())
                optimizer.assert_not_called()
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
