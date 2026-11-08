"""Behavioral CPU controls for candidate geometry, ties, units and path guards."""
import unittest
from pathlib import Path
import numpy as np
import faiss
from scripts.context_mixture import deep_position as dp


class DeepPositionTests(unittest.TestCase):
    def test_rectangular_spatial_permutation_is_not_same_cell(self):
        # All query tokens have exact global matches, deliberately at wrong cells.
        q=np.zeros((6,384),np.float32);q[np.arange(6),np.arange(6)]=1
        r=np.repeat(np.roll(q,1,axis=0)[None],32,axis=0)
        keep=np.ones((2,3),bool)
        all_d,same,ids=dp.same_cell(q,r,keep)
        index=faiss.IndexFlatL2(384);index.add(r.reshape(-1,384))
        full,_=index.search(q,1)
        np.testing.assert_array_equal(full,np.zeros((6,1),np.float32))
        np.testing.assert_array_equal(same,np.ones((2,3)))
        np.testing.assert_array_equal(ids,np.zeros((2,3),np.int16))
        self.assertEqual(all_d.shape,(32,6))

    def test_canonical_mode_and_mask_do_not_change_unmasked_candidates(self):
        q=np.zeros((6,384),np.float32);q[:,0]=1
        r=np.zeros((32,6,384),np.float32);r[:,:,1]=1
        r[19,4]=q[4];r[21,4]=q[4]
        keep=np.array([[False,True,False],[True,True,True]])
        all_d,same,ids=dp.same_cell(q,r,keep)
        self.assertEqual(ids[1,1],19)
        self.assertEqual(same[1,1],0)
        self.assertEqual(same[0,0],0)
        self.assertEqual(all_d[0,0],1)
        self.assertEqual(same[0,1],1)

    def test_global_subset_relation_and_half_squared_l2_units(self):
        rng=np.random.default_rng(20261108)
        q=dp.normalize(rng.normal(size=(12,384)))
        refs=np.stack([dp.normalize(rng.normal(size=(12,384))) for _ in range(32)])
        keep=np.ones((3,4),bool);all_d,same,ids=dp.same_cell(q,refs,keep)
        full=.5*np.square(q.astype(float)[:,None]-refs.reshape(-1,384).astype(float)[None]).sum(-1).min(1)
        self.assertTrue(np.all(full<=same.ravel()+1e-12))
        for cell in range(12):
            values=[sum((float(q[cell,k])-float(refs[j,cell,k]))**2 for k in range(384))/2 for j in range(32)]
            self.assertAlmostEqual(same.ravel()[cell],min(values),places=13)
            self.assertEqual(ids.ravel()[cell],int(np.argmin(values)))

    def test_invalid_mode_count_and_grid_fail(self):
        q=np.ones((6,384),np.float32)
        for r,k in [(np.ones((31,6,384)),np.ones((2,3),bool)),(np.ones((32,5,384)),np.ones((2,3),bool)),(np.ones((32,6,384)),np.ones((3,3),bool))]:
            with self.assertRaises(AssertionError):dp.same_cell(q,r,k)
        with self.assertRaises(AssertionError):dp.normalize(np.zeros((6,384)))

    def test_paired_bootstrap_zero_effect_and_known_direction(self):
        rows=[]
        for label in (0,1):
            for i in range(3):
                for arm in dp.ARMS:
                    pred=1 if label==0 and arm.startswith('Same') else label
                    rows.append(dict(dataset='toy',class_name='toy',image=f'{label}/{i}',label=label,arm=arm,pred=pred))
        b=dp.bootstrap(rows)
        for r in b['intervals']:
            self.assertEqual(r['same_minus_cross']['fp'],dict(lower=3.,upper=3.))
            self.assertEqual(r['same_minus_cross']['fn'],dict(lower=0.,upper=0.))
            self.assertEqual(r['same_minus_cross']['fpr'],dict(lower=1.,upper=1.))
            self.assertEqual(r['same_minus_cross']['recall'],dict(lower=0.,upper=0.))

    def test_records_reject_duplicate_extra_missing_role_and_q95_changes(self):
        from copy import deepcopy
        sc=dict(dataset='toy',class_name='toy',calibration=[f'cal/{i}' for i in range(20)],test=['test'])
        rows=[dict(dataset='toy',class_name='toy',image=im,role='calibration' if im.startswith('cal/') else 'test',scores={a:float(i) for a in dp.ARMS}) for i,im in enumerate(sc['calibration']+sc['test'])]
        maps=[{k:v for k,v in r.items() if k!='scores'} for r in rows]
        taus={'toy/toy':{a:float(np.quantile(np.arange(20),.95)) for a in dp.ARMS}}
        dp.validate_records([sc],rows,maps,taus)
        mutations=[]
        r=deepcopy(rows);r[-1]=deepcopy(r[0]);mutations.append((r,maps,taus))
        r=deepcopy(rows);r[-1]['image']='other';mutations.append((r,maps,taus))
        mutations.append((rows[:-1],maps,taus))
        r=deepcopy(rows);r[-1]['role']='calibration';mutations.append((r,maps,taus))
        r=deepcopy(rows);r[0]['scores']['Same_native']=float('nan');mutations.append((r,maps,taus))
        t=deepcopy(taus);t['toy/toy']['Same_native']+=.1;mutations.append((rows,maps,t))
        m=deepcopy(maps);m[-1]=deepcopy(m[0]);mutations.append((rows,m,taus))
        for r,m,t in mutations:
            with self.assertRaises(AssertionError):dp.validate_records([sc],r,m,t)

    def test_frozen_outputs_are_not_writable_destinations(self):
        for root in (dp.OLD,dp.CONTEXT,dp.ROOT/'report',dp.ROOT/'research/outputs/writing_20261020'):
            for p in [root,root/'new_child']:
                with self.assertRaises(AssertionError):dp.writable_destination(p)
        self.assertEqual(dp.writable_destination('/tmp/ab015-new-output'),Path('/tmp/ab015-new-output'))


if __name__=='__main__':unittest.main()
