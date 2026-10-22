import unittest
import numpy as np
from research.course.p3_rhpm_v1 import maps,choose,CORE,projection_basis,random_basis
class RHPMTest(unittest.TestCase):
 def setUp(self):
  self.d=np.random.default_rng(1).random((1024,4,9)).astype(np.float32);self.keep=np.ones((32,32),bool)
 def test_monotonic_and_deterministic(self):
  a,_,_=maps(self.d,self.keep,17,'a','x',False);b,_,_=maps(self.d,self.keep,17,'a','x',False)
  self.assertTrue(np.all(a['C1']<=a['C0']))
  for k in a:np.testing.assert_array_equal(a[k],b[k])
 def test_holdout(self):
  _,a,_=maps(self.d,self.keep,17,'a','x',False)
  d=self.d.copy();ids=np.arange(1024).reshape(32,32)[:16,:16].ravel();d[ids]=0;d[ids,:,1]=-.5
  _,b,_=maps(d,self.keep,17,'a','x',False)
  self.assertEqual(a['C3'][0]['states'],b['C3'][0]['states'])
 def test_shared_responds(self):
  d=np.ones_like(self.d);d[:,:,4]=.9
  d[np.arange(1024).reshape(32,32)[:16,:16].ravel(),:,1]=0
  _,a,_=maps(d,self.keep,17,'a','x',False)
  self.assertNotEqual(a['C2']['states'],a['C3'][0]['states'])
 def test_fallback_ties_invalid(self):
  np.testing.assert_array_equal(choose(self.d,np.arange(63),CORE,.75)[0],[4]*4)
  np.testing.assert_array_equal(choose(np.ones_like(self.d),np.arange(1024),CORE,.75)[0],[4]*4)
  d=self.d.copy();d[0,0,0]=np.nan
  with self.assertRaises(ValueError):maps(d,self.keep,17,'a','x',False)
 def test_projection(self):
  b,v=projection_basis(np.diag(np.r_[np.arange(1,9),np.zeros(376)]))
  self.assertEqual(b.shape,(384,8));np.testing.assert_allclose(b.T@b,np.eye(8))
  r=random_basis(8,'a',17);np.testing.assert_allclose(r.T@r,np.eye(8),atol=1e-12)
  self.assertEqual(projection_basis(np.zeros((384,384)))[0].shape,(384,0))
 def test_pool_and_retained(self):
  _,a,r=maps(self.d,self.keep,17,'a','x')
  for k in range(4):self.assertEqual(len(a['C3'][k]['pool']),len(a['C6'][k]['pool']))
  p=np.array(a['C3'][0]['pool']);order=r['C3_0_order']
  for source in range(4):
   for state in range(9):np.testing.assert_array_equal(order[:,source,state],p[np.argsort(self.d[p,source,state],kind='stable')])
if __name__=='__main__':unittest.main()
