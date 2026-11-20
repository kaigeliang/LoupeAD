import unittest
import numpy as np
from .core import geometry,occupancy,validate_arrays,image_metrics,pixel_contributions,stratified_image_bootstrap_difference


def arrays():
 d=np.array([[[.1,.5],[.2,0]],[[.4,.3],[.5,0]],[[.6,.4],[.4,0]],[[.7,.8],[.6,0]]]);order=np.argsort(d,axis=0,kind='stable');full=d.min(0);margin=np.take_along_axis(d,order[1:2],axis=0)[0]-full;loo=np.stack([np.min(np.delete(d,i,axis=0),axis=0) for i in range(4)]);return dict(source_distance=d,full=full,loo=loo,keep=np.array([[1,1],[1,0]],bool),winner=order[0],margin=margin,influence=loo-full)

class AttributionTest(unittest.TestCase):
 def test_source_algebra_and_corruption(self):
  z=arrays();validate_arrays(z);z['influence'][0,0,0]+=.1
  with self.assertRaises(ValueError):validate_arrays(z)
 def test_empty_keep_and_top_ties(self):
  z=arrays();z['keep'][:]=False;z['full'][:]=0
  m=image_metrics(z);self.assertFalse(m['top_valid']);self.assertIsNone(m['top_winner_share']);self.assertEqual(m['top_indices'],[3])
 def test_resize_crop_and_projection(self):
  self.assertEqual(geometry((100,103),(32,32))['resized_hw'],[461,448])
  with self.assertRaises(ValueError):geometry((100,103),(33,32))
  mask=np.ones((103,100),np.uint8);a,g=occupancy(mask,(32,32),'area');n,_=occupancy(mask,(32,32),'nearest')
  np.testing.assert_allclose(a,1);np.testing.assert_allclose(n,1);self.assertEqual(g['discarded_bottom_right'],[13,0])
 def test_empty_top_cells_are_invalid(self):
  z=arrays();z['full'][:]=0;z['loo'][:]=0;z['keep'][:]=False
  rows=pixel_contributions(z,np.zeros((2,2)))
  self.assertTrue(all(r['full_top_source_count'] is None and r['new_top_count'] is None for r in rows))
 def test_nearest_and_area_small_defect_differ(self):
  mask=np.zeros((448,448),np.uint8);mask[1,1]=1
  a,_=occupancy(mask,(32,32),'area');n,_=occupancy(mask,(32,32),'nearest')
  self.assertGreater(a[0,0],0);self.assertEqual(n[0,0],0);self.assertAlmostEqual(float(a.sum()),1/196,places=8)
 def test_authorization_denied_before_input_access(self):
  import tempfile,json
  from pathlib import Path
  from .run import execute
  with tempfile.TemporaryDirectory() as tmp:
   permit=Path(tmp)/'permit.json';permit.write_text(json.dumps({'execution_permitted':False}))
   with self.assertRaises(PermissionError):execute('/nonexistent',Path(tmp)/'not-created',permit)
   self.assertFalse((Path(tmp)/'not-created').exists())
 def test_bins_and_exact_signed_decomposition(self):
  z=arrays();occ=np.array([[0,.2],[.5,1]]);rows=pixel_contributions(z,occ)
  self.assertEqual([r['kept_cells'] for r in rows[::4]],[1,1,1])
  for i in range(4):
   k=max(1,int(z['full'].size*.01));expected=np.sort(z['loo'][i].ravel())[-k:].mean()-np.sort(z['full'].ravel())[-k:].mean()
   self.assertAlmostEqual(sum(r['signed_score_delta_component'] for r in rows if r['source']==i),expected)
 def test_bootstrap_determinism_and_empty(self):
  a=stratified_image_bootstrap_difference([1,2],[3,4],repeats=100);self.assertEqual(a,stratified_image_bootstrap_difference([1,2],[3,4],repeats=100));self.assertIsNone(stratified_image_bootstrap_difference([], [1])['ci95'])

if __name__=='__main__':unittest.main()
