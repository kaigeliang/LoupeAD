import unittest
from fractions import Fraction
import numpy as np
from scripts.ea_calibration.common import ROOT,CM,read,gz,rank_threshold,transform

class CalibrationTests(unittest.TestCase):
    def test_matched_tail_integer_rank(self):
        self.assertEqual(Fraction(51-49,51),Fraction(204-196,204))
        self.assertEqual(rank_threshold(np.arange(203),196),195)
        self.assertEqual(rank_threshold(np.arange(203),194),193)
        self.assertEqual(rank_threshold(np.arange(50),49),48)

    def test_ties_and_invalid_scores(self):
        t=rank_threshold([1.]*203,196)
        self.assertFalse(np.any(np.array([1.]*203)>t))
        for a,r in [([1,float('nan')],1),([1],2),([1],0)]:
            with self.assertRaises(AssertionError):rank_threshold(a,r)

    def test_frozen_transform_all_normals(self):
        rows=gz(ROOT/'research/outputs/course_p3_readout_v1/scalar_features.json.gz')
        idx={(r['configuration'],r['image']):r for r in rows};pars=read(CM/'parameters/primary.json')
        old=gz(CM/'scores/primary.json.gz');n=0
        for r in old:
            if r['role']!='calibration':continue
            v=transform(idx['ac_common448',r['image']],idx[r['configuration'],r['image']],pars[r['configuration']][r['class_name']])
            for a,s in v.items():self.assertAlmostEqual(s,r['scores'][a],places=12);n+=1
        self.assertEqual(n,1800*13)

    def test_budget_disjoint_all_reference_seeds(self):
        m=read(ROOT/'research/outputs/course_p1p2/manifest.json');b=read(ROOT/'research/outputs/p3_direction_d041/normal_budget_plan.json')
        for cls,p in m['classes'].items():
            extra=set(b['classes'][cls]['additional_threshold_ids']);refs={i for x in p['references'].values() for ids in x.values() for i in ids}
            self.assertEqual(len(extra),153);self.assertFalse(extra & (refs|set(p['calibration']+p['test']+p['validation'])))

if __name__=='__main__':unittest.main()
