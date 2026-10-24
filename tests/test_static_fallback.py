import unittest
import numpy as np
from scripts.static_fallback.core import routes,amap,top,fit,score
class StaticFallbackTests(unittest.TestCase):
    def geometry(self,reasons):
        return {'geometry':[{'mode':'static','reasons':[],'boxes':[(0,0,1,1)]},{'mode':'moving','reasons':reasons,'boxes':None if reasons else [(0,0,1,1)]}]}
    def test_raw_routing_and_whole_preservation(self):
        choice=routes([self.geometry([]),self.geometry(['out_of_bounds'])]);self.assertEqual(choice.tolist(),[2,0])
        whole=np.zeros((2,3,2,2));whole[:,0]=8
        crop=np.zeros((2,4,2,2));crop[:,0]=12;crop[:,2]=20
        support=np.ones((2,2,2,2),bool);support[:,:,0,0]=False
        p={'whole_iqr':2,'crop_iqr':4}
        moving=amap(whole,crop,support,0,choice,p);fallback=amap(whole,crop,support,1,choice,p)
        self.assertEqual(moving[1,1],4.5);self.assertEqual(fallback[1,1],3.5)
        self.assertEqual(moving[0,0],4);self.assertEqual(fallback[0,0],4)
    def test_unqualified_static_is_not_silently_used(self):
        g=self.geometry(['out_of_bounds']);g['geometry'][0]['reasons']=['out_of_bounds']
        with self.assertRaises(AssertionError):routes([g])
    def test_calibration_rank_and_strict_ties(self):
        p={'top':fit(np.arange(50)),'max':fit(np.arange(50)*2)}
        v=score(np.arange(50),np.arange(50)*2,p);tau=np.sort(v)[48]
        self.assertEqual(int((v>tau).sum()),1);self.assertFalse(v[48]>tau)
        with self.assertRaises(AssertionError):fit(np.ones(50))
    def test_top_uses_frozen_floor_count(self):
        a=np.arange(448*448,dtype=float).reshape(448,448)
        self.assertEqual(top(a),a.ravel()[-2007:].mean())
if __name__=='__main__':unittest.main()
