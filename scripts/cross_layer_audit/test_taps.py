import unittest
import numpy as np
from .taps import extract_taps,compare_l12
class Fake:
 num_register_tokens=0;patch_size=14;training=False;chunked_blocks=False;blocks=[None]*12;embed_dim=384
 def parameters(self):return []
 def __init__(self):self.calls=0
 def get_intermediate_layers(self,x,**kw):
  import torch
  assert torch.is_inference_mode_enabled()
  self.calls+=1;assert kw=={'n':[2,5,8,11],'reshape':False,'return_class_token':False,'norm':True}
  return [np.full((1,6,384),i,dtype=np.float32) for i in range(4)]
class Tests(unittest.TestCase):
 def test_no_forward_without_authorization(self):
  m=Fake()
  with self.assertRaises(PermissionError):extract_taps(m,np.zeros((1,3,28,42),np.float32),(2,3))
  self.assertEqual(m.calls,0)
 def test_indices_norm_and_rectangular_shape(self):
  m=Fake();r=extract_taps(m,np.zeros((1,3,28,42),np.float32),(2,3),authorized=True)
  self.assertEqual(list(r),[3,6,9,12]);self.assertEqual(m.calls,1);self.assertEqual(r[12].shape,(6,384))
 def test_register_and_geometry_rejected(self):
  m=Fake();m.num_register_tokens=4
  with self.assertRaises(ValueError):extract_taps(m,np.zeros((1,3,28,42),np.float32),(2,3),authorized=True)
  self.assertEqual(m.calls,0)
 def test_training_model_is_rejected(self):
  m=Fake();m.training=True
  with self.assertRaises(ValueError):extract_taps(m,np.zeros((1,3,28,42),np.float32),(2,3),authorized=True)
  self.assertEqual(m.calls,0)
 def test_l12_feature_tolerance_explicit(self):
  a=np.ones((6,384),np.float32);b=a.copy();b[0,0]+=0.001
  self.assertEqual(compare_l12(a,a,atol=0)['max_abs_error'],0)
  with self.assertRaises(ValueError):compare_l12(a,b,atol=0.0001)
if __name__=='__main__':unittest.main()
