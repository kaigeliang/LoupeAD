import sys, unittest, copy, os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,os.environ.get('AB16_SOURCE_ROOT','/Users/kaigeliang/course/y3/cv/project/robustness-next-plan'))
import numpy as np
import torch
import faiss
from scripts.retrieval_evidence.core import Evidence, EvidenceHead, corrected_grid, paired_loss
from scripts.retrieval_evidence.retrieval import SourceBank, retrieve, windows
from scripts.retrieval_evidence.data import episode, proxy, patch_labels, sampled_cells
from scripts.retrieval_evidence.evaluation import scoring_support, paired_decisions
from scripts.retrieval_evidence.core import ARMS

from scripts.retrieval_evidence.runtime import configure_cpu
LIMITER=configure_cpu()
from threadpoolctl import threadpool_limits
SINGLE=threadpool_limits(limits=1)
torch.set_num_threads(1);faiss.omp_set_num_threads(1)

def evidence():
    torch.manual_seed(20261109)
    q=torch.nn.functional.normalize(torch.randn(2,9,384),dim=-1)
    r=torch.nn.functional.normalize(torch.randn(2,4,4,9,384),dim=-1)
    return Evidence(q,torch.ones(2,9,dtype=torch.bool),r,torch.ones(2,4,4,9,dtype=torch.bool),torch.rand(2,4,4),torch.rand(2,dtype=torch.float64))

def active(arm):
    torch.manual_seed(341)
    h=EvidenceHead(arm)
    last=h.linear if arm=='signed_linear' else h.decoder.output[-1]
    with torch.no_grad():
        last.weight.normal_(0,.2);last.bias.fill_(.1)
        if hasattr(h,'relative'):h.relative.normal_(0,.1)
    return h.eval()

def mutated(e):
    x=copy.deepcopy(e);x.query=torch.randn_like(x.query);x.reference=torch.randn_like(x.reference)
    x.query_valid[:,::2]=False;x.query_valid[:,4]=True
    x.reference_valid[...,::2]=False;x.reference_valid[...,4]=True
    return x

class Independent(unittest.TestCase):
    def test_all_heads_fp64_base_identity(self):
        e=evidence()
        for arm in ARMS:
            x=copy.deepcopy(e);x.shuffled=arm=='shuffled_reference'
            z=EvidenceHead(arm).eval()(x)
            torch.testing.assert_close(z,torch.zeros_like(z),rtol=0,atol=0)
        h=active('distance_only');x=copy.deepcopy(e);x.base=x.base*.1
        self.assertGreater(float((h(e)-h(x)).abs().max()),1e-8)
    def test_invalid_neighborhood_values_do_not_leak(self):
        e=evidence();e.query_valid[:,0]=False;e.reference_valid[...,0]=False
        x=copy.deepcopy(e);x.query[:,0]=11;x.reference[...,0,:]=12
        h=active('full');torch.testing.assert_close(h(e),h(x),rtol=0,atol=0)
    def test_fractional_GT_support_bruteforce(self):
        for gh,gw,h,w in [(2,3,5,7),(3,2,7,5),(4,4,3,3)]:
            for cell in range(gh*gw):
                score=np.zeros((gh,gw));score.flat[cell]=1
                r,c=divmod(cell,gw)
                for y in range(h):
                    for x in range(w):
                        gt=np.zeros((h,w),bool);gt[y,x]=1
                        expected=max(y,r*h/gh)<min(y+1,(r+1)*h/gh) and max(x,c*w/gw)<min(x+1,(c+1)*w/gw)
                        self.assertEqual(scoring_support(score,np.ones_like(score,bool),gt)['supported'],expected)
        base=[dict(dataset='x',class_name='c',image='0',label=1,pred=0),dict(dataset='x',class_name='c',image='1',label=1,pred=1)]
        alt=[{**base[0],'pred':1,'gt_supported':False},{**base[1],'pred':0,'gt_supported':False}]
        result=paired_decisions(base,alt)
        self.assertTrue(result['per_class_FN_protection']);self.assertFalse(result['GT_protection'])
    def test_permissions_deny_before_side_effect(self):
        import tempfile
        from scripts.retrieval_evidence.runtime import permission
        from scripts.retrieval_evidence.training import train_heads
        from scripts.retrieval_evidence.features import OfficialEncoder
        with self.assertRaises(PermissionError):permission('training')
        with self.assertRaises(PermissionError):OfficialEncoder('/not/readable')
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            dest=Path(tmp)/'nooutput'
            with self.assertRaises(PermissionError):train_heads(None,dest)
            self.assertFalse(dest.exists())
    def test_zero_positive_stops_before_optimizer(self):
        import tempfile
        from unittest.mock import patch
        from scripts.retrieval_evidence.training import train_heads
        class Provider:
            def require_qualified(self):pass
            def positive_support_count(self):return {'self_paste':0,'local_erase':0}
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            dest=Path(tmp)/'nooutput'
            with patch('scripts.retrieval_evidence.training.permission',return_value={'permissions':{'training':True}}), patch('torch.optim.AdamW',side_effect=AssertionError('must not construct optimizer')):
                with self.assertRaisesRegex(RuntimeError,'Zero usable positive'):
                    train_heads(Provider(),dest,budget=object())
            self.assertFalse(dest.exists())
    def test_implementation_source_binding_failure(self):
        from unittest.mock import patch
        from scripts.retrieval_evidence import runtime
        target='scripts/retrieval_evidence/core.py';original=runtime.sha
        def altered(path):
            return '0'*64 if str(path).endswith(target) else original(path)
        with patch.object(runtime,'sha',side_effect=altered):
            with self.assertRaisesRegex(RuntimeError,target):runtime.permission('metadata')
    def test_nonzero_ablations(self):
        e=evidence();x=mutated(e)
        h=active('query_only');x.query=e.query;x.query_valid=e.query_valid
        x.distances=torch.rand_like(x.distances);x.base*=3
        torch.testing.assert_close(h(e),h(x),rtol=0,atol=0)
        x=mutated(e);x.distances=e.distances
        h=active('distance_only');torch.testing.assert_close(h(e),h(x),rtol=0,atol=0)
        x=mutated(e);x.reference=e.reference;x.reference_valid=e.reference_valid
        x.distances=torch.rand_like(x.distances);x.base*=3
        h=active('retrieved_reference_only');torch.testing.assert_close(h(e),h(x),rtol=0,atol=0)
    def test_neighbors_connected_and_detached(self):
        e=evidence();e.query.requires_grad_();h=active('full');outputs=[]
        def hook(m,args,out):
            if out.ndim==3:out.retain_grad();outputs.append(out)
        handle=h.projection.register_forward_hook(hook)
        h(e).sum().backward();handle.remove()
        self.assertEqual(len(outputs),1)
        self.assertTrue(bool((outputs[0].grad.abs().sum((0,2))>0).all()))
        self.assertIsNone(e.query.grad)
    def test_source_exchangeability(self):
        e=evidence();x=copy.deepcopy(e);p=[2,0,3,1]
        for key in ('reference','reference_valid','distances'):setattr(x,key,getattr(e,key)[:,p])
        for arm in ('full','residual_only_nonlinear','signed_linear','distance_only'):
            h=active(arm);torch.testing.assert_close(h(e),h(x),rtol=1e-5,atol=1e-6)
    def test_zero_grid_identity_and_bounds(self):
        base=torch.tensor([[0.,.00000001,.123456789],[.8,1.,2.]],dtype=torch.float64)
        keep=torch.tensor([[1,1,1],[0,1,1]],dtype=torch.bool);base[~keep]=0
        self.assertTrue(torch.equal(corrected_grid(base,torch.zeros_like(base,dtype=torch.float32),keep),base))
        z=torch.tensor([[-100.,-1,0],[.2,1,100]],dtype=torch.float32)
        out=corrected_grid(base,z,keep)
        self.assertTrue(bool(((out[keep]>=base[keep]/np.e-1e-14)&(out[keep]<=base[keep]*np.e+1e-14)).all()))
    def test_reference_all_angles_ties_and_windows(self):
        f=np.zeros((6,384),np.float32);f[:,0]=1
        bank=SourceBank('a',[(a,f,(2,3)) for a in range(0,360,45)])
        d,ids=bank.search(f[:1]);np.testing.assert_array_equal(ids,[[0,1,2,3]])
        np.testing.assert_array_equal(d,np.zeros((1,4)))
        raw=np.arange(6*384,dtype=np.float32).reshape(6,384)
        w,v=windows(raw,(2,3),np.array([2,3]))
        self.assertFalse(v[0,5]);self.assertFalse(v[1,3])
        np.testing.assert_array_equal(w[0,7],raw[5]);np.testing.assert_array_equal(w[1,1],raw[0])
    def test_global_shuffle_before_selection(self):
        rng=np.random.default_rng(4);q=rng.normal(size=(6,384)).astype(np.float32)
        banks=[SourceBank(str(j),[(a,rng.normal(size=(6,384)).astype(np.float32),(2,3)) for a in range(0,360,45)]) for j in range(4)]
        keep=np.array([[1,0,1],[0,1,0]],bool);m=retrieve(q,(2,3),keep,banks)
        plain=m.evidence(np.arange(3));shuffled=m.evidence(np.array([2,0]),True)
        for s in range(4):
            expected=np.roll(plain.reference[:,s].numpy().reshape(12,9,384),-6,axis=0).reshape(3,4,9,384)[[2,0]]
            np.testing.assert_array_equal(shuffled.reference[:,s],expected)
        np.testing.assert_array_equal(shuffled.distances,plain.distances[[2,0]])
        self.assertTrue(shuffled.shuffled)
        with self.assertRaises(ValueError):active('full')(shuffled)
        empty=retrieve(q,(2,3),np.zeros((2,3),bool),banks)
        self.assertEqual(len(empty.cells),0)
    def test_roles_and_sampler(self):
        rows=[dict(dataset='x',class_name='c',source_id=f'x|{j:02}',role='fit' if j<9 else 'proxy_val') for j in range(12)]
        for validation in (False,True):
            for step in range(80):
                e=episode(rows,step,validation);ids=[e['query']['source_id']]+[r['source_id'] for r in e['bank_a']+e['bank_b']]
                self.assertEqual(len(set(ids)),9)
                self.assertEqual(e['query']['role'],'proxy_val' if validation else 'fit')
                self.assertTrue(all(r['role']=='fit' for r in e['bank_a']+e['bank_b']))
        keep=np.ones((4,5),bool);labels=np.zeros((4,5),np.int8);labels[2,3]=1
        n,p=sampled_cells(np.ones((4,5)),np.ones((4,5)),keep,labels,keep,0)
        self.assertTrue(set(n[64:]).issubset({0,1}));self.assertEqual(set(p),{13})
    def test_proxy_regions_and_loss(self):
        rng=np.random.default_rng(4);rgb=rng.random((84,98,3));keep=np.ones((6,7),bool)
        for kind in ('self_paste','local_erase','scratch','sham'):
            out,mask,record=proxy(rgb,keep,'source',kind)
            np.testing.assert_array_equal(out[~mask],rgb[~mask]) if kind!='sham' else None
            labels,area=patch_labels(mask,kind=='scratch')
            self.assertTrue(np.array_equal(labels==1,area>0 if kind=='scratch' else area>=.5))
        za=torch.tensor([-2.,.1,1.]);zb=torch.tensor([-.2,1.2,3.]);y=torch.tensor([0.,0.,1.])
        total,parts=paired_loss(za,zb,y);nopair,_=paired_loss(za,zb,y,'no_pair')
        torch.testing.assert_close(total-nopair,.1*parts['pair'])

if __name__=='__main__':unittest.main(verbosity=2)
