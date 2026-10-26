"""Scientific invariants for the CPU proxy diagnostic, without source images."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

PATH=Path(__file__).resolve().parents[1]/'scripts/research/semantic_qualification.py'
spec=importlib.util.spec_from_file_location('semantic_qualification',PATH)
sq=importlib.util.module_from_spec(spec);spec.loader.exec_module(sq)


class ProxyInvariants(unittest.TestCase):
    def test_missing_part_is_unknown_and_does_not_create_background(self):
        a=np.array([[0,1,1],[2,2,255]],dtype=np.uint8)
        b=sq.perturb(a,'missing_one_part_unknown','aa')
        self.assertTrue(np.array_equal(a==0,b==0))
        self.assertTrue(np.array_equal(a,np.array([[0,1,1],[2,2,255]],dtype=np.uint8)))
        self.assertTrue(np.any((a!=255)&(b==255)))

    def test_shift_is_unknown_padding_not_wraparound(self):
        a=np.zeros((20,20),np.uint8);a[:,0]=2
        b=sq.perturb(a,'shift_x_plus7','aa')
        self.assertTrue(np.all(b[:,:7]==255))
        self.assertTrue(np.all(b[:,7]==2))
        self.assertTrue(np.all(b[:,8:]==0))

    def test_uncertainty_morphology_cannot_create_safe_background(self):
        a=np.zeros((40,40),np.uint8);a[10:30,10:30]=1
        for name in ('erode_fg7_unknown','dilate_fg7_unknown'):
            b=sq.perturb(a,name,'ab')
            self.assertFalse(np.any((a!=0)&(b==0)))

    def test_shuffle_changes_between_images_not_global_rename(self):
        a=np.array([[0,1,2,3,255]],np.uint8)
        outputs=[sq.shuffled(a,format(i,'x')) for i in range(20)]
        self.assertGreater(len({x.tobytes() for x in outputs}),1)
        for b in outputs:
            self.assertEqual(b[0,0],0);self.assertEqual(b[0,-1],255)
            self.assertEqual(sorted(b[0,1:4]),[1,2,3])

    def test_loio_holds_out_all_blobs_of_one_image(self):
        rows=[dict(case_id=cid,blob_id=i,label=label,part_proxy=role,class_name='candle')
              for cid,entries in [('a',[(0,1),(0,2)]),('b',[(1,1)]),('c',[(0,2)])]
              for i,(label,role) in enumerate(entries)]
        _,first=sq.loio(rows,'part_proxy')
        changed=[dict(r,label=1-r['label']) if r['case_id']=='a' else r for r in rows]
        _,second=sq.loio(changed,'part_proxy')
        self.assertEqual([r['score'] for r in first if r['case_id']=='a'],
                         [r['score'] for r in second if r['case_id']=='a'])
        self.assertEqual(sum(r['weight'] for r in first if r['case_id']=='a'),1)

    def test_unknown_score_and_weighted_auc(self):
        rows=[dict(case_id='a',blob_id=1,label=1,part_proxy=255,class_name='candle'),
              dict(case_id='b',blob_id=2,label=0,part_proxy=255,class_name='candle')]
        value,pred=sq.loio(rows,'part_proxy')
        self.assertEqual(value,.5)
        self.assertEqual([p['score'] for p in pred],[.5,.5])
        self.assertEqual(sq.auc([0,1],[.1,.9],[1,1]),1)

    def test_lpo_identical_roles_tie_with_unequal_class_counts(self):
        rows=[dict(case_id=str(i),blob_id=0,label=int(i>=3),part_proxy=1,class_name='candle') for i in range(7)]
        value,pairs,status=sq.lpo(rows,'part_proxy')
        self.assertEqual(value,.5)
        self.assertEqual(len(pairs),12)
        for pair in pairs:
            self.assertEqual(pair['positive_scores'],pair['negative_scores'])
            self.assertNotIn(pair['positive_case'],pair['training_image_ids'])
            self.assertNotIn(pair['negative_case'],pair['training_image_ids'])

    def test_lpo_does_not_estimate_without_other_negative_image(self):
        rows=[dict(case_id=str(i),blob_id=0,label=int(i>0),part_proxy=1,class_name='fryum') for i in range(4)]
        value,pairs,status=sq.lpo(rows,'part_proxy')
        self.assertIsNone(value);self.assertEqual(pairs,[])
        self.assertTrue(status.startswith('NOT_ESTIMABLE'))


if __name__=='__main__':unittest.main()
