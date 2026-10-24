"""Synthetic-only local-response checks; no dataset scores/maps are consumed."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import extract_local_responses as m


def inputs(hf):
    maps={a:np.asarray(hf,dtype=np.float32).copy() for a in m.base.MAPS}
    tau={a:1. for a in m.base.MAPS}
    scales={a:{'iqr':1.} for a in ('W','H','L')}
    return maps,tau,scales


class LocalResponseTests(unittest.TestCase):
    def test_actual_threads_after_OpenCV(self):
        # Exercise the operation that opened the 152-thread pool in failed01.
        rgb = np.ones((1168,1284,3),np.uint8)
        transform = np.asarray([[1,0,34],[0,1,-21]],dtype=np.float32)
        m.cv2.warpAffine(rgb,transform,(1284,1168),flags=m.cv2.INTER_NEAREST,
                        borderMode=m.cv2.BORDER_REFLECT_101)
        observation=m.thread_observation('synthetic_native_warp')
        self.assertFalse(observation['opencv_opencl'])
        if observation['linux_task_count'] is not None:self.assertEqual(observation['linux_task_count'],1)

    def test_ties_bbox_and_twelve_features(self):
        a=np.zeros((80,80),np.float32);a[20,20]=3;a[20,21]=3;a[21,20]=2
        maps,tau,scales=inputs(a)
        b,cc=m.blob_features(maps,tau,scales)
        self.assertEqual(len(b),1);r=b[0];f=r['features']
        self.assertEqual(tuple(f),m.FEATURES)
        self.assertEqual(r['bbox_xyxy'],[20,20,22,22]);self.assertEqual(r['peak_xy'],[20,20])
        self.assertEqual(f['area'],3);self.assertEqual(f['area_fraction'],3/6400)
        self.assertEqual(f['bbox_fill'],.75);self.assertEqual(f['peak_over_pixel_threshold'],3.)
        self.assertAlmostEqual(f['mean_excess_over_pixel_threshold'],5/3)
        self.assertEqual(f['peak_border_distance'],20);self.assertEqual(f['border14_fraction'],0.)
        self.assertEqual(f['ring_contrast_ratio'],1.)
        self.assertEqual(f['WH_contribution_ratio'],.5)

    def test_eight_connected(self):
        a=np.eye(3,dtype=np.float32)*2
        b,cc=m.blob_features(*inputs(a))
        self.assertEqual(len(b),1);self.assertEqual(b[0]['features']['area'],3)

    def test_strict_support_and_threshold(self):
        a=np.zeros((80,80),np.float32);a[20,20:23]=2
        maps,tau,scales=inputs(a)
        maps['W'][20,20:23]=[1,2,0]
        maps['H'][20,20:23]=[3,2,4]
        maps['L'][20,20:23]=1
        b,_=m.blob_features(maps,tau,scales)
        self.assertEqual(b[0]['features']['W_support_fraction'],1/3)
        self.assertEqual(b[0]['features']['H_support_fraction'],1.)
        self.assertEqual(b[0]['features']['L_support_fraction'],0.)
        self.assertEqual(b[0]['features']['WH_contribution_ratio'],.25)
        a.fill(1);b,_=m.blob_features(*inputs(a));self.assertEqual(b,[])

    def test_annulus_exact_boundaries_all_positives_excluded(self):
        a=np.zeros((90,90),np.float32);p=np.zeros_like(a,dtype=bool)
        a[40,54]=100 # d14: excluded
        a[40,55]=15;a[40,68]=28;a[40,69]=200 # d29: excluded
        a[40,60]=300;p[40,60]=True # any HF-positive excluded
        v,box=m.peak_ring(a,p,40,40)
        self.assertEqual(box,[12,12,69,69]);self.assertEqual(len(v),2407)
        self.assertIn(15,v);self.assertIn(28,v)
        self.assertFalse(any(x in v for x in [100,200,300]))

    def test_ring_edge_and_empty(self):
        a=np.zeros((30,30),np.float32);p=np.zeros_like(a,dtype=bool)
        v,box=m.peak_ring(a,p,0,0)
        self.assertEqual(len(v),29*29-15*15);self.assertEqual(box,[0,0,29,29])
        v,_=m.peak_ring(a,np.ones_like(p),0,0);self.assertEqual(len(v),0)
        b,_=m.blob_features(*inputs(np.full((30,30),2,np.float32)))
        self.assertIsNone(b[0]['features']['ring_contrast_ratio']);self.assertFalse(b[0]['ring_valid'])

    def test_ratio_invalid_no_epsilon(self):
        for numerator,denominator in [(1,0),(1,-1),(np.inf,1),(1,np.nan)]:self.assertIsNone(m.ratio(numerator,denominator))
        a=np.zeros((10,10),np.float32);a[2,2]=1
        maps,tau,scales=inputs(a);tau['HF']=0;maps['W'].fill(0);maps['H'].fill(0)
        b,_=m.blob_features(maps,tau,scales)
        for feature in ['peak_over_pixel_threshold','mean_excess_over_pixel_threshold','WH_contribution_ratio']:
            self.assertIsNone(b[0]['features'][feature]);self.assertFalse(b[0]['validity'][feature])

    def test_zero_blobs_preserve_gt_sidecar(self):
        b,cc=m.blob_features(*inputs(np.zeros((30,30),np.float32)))
        gt=np.zeros((30,30),np.uint8);gt[10,10]=1
        d,_=m.match_gt(gt,b,cc)
        self.assertEqual(b,[]);self.assertEqual(d['blob_matches'],[])
        self.assertEqual(d['gt_components'][0]['area'],1)

    def test_GT_peak_vs_edge_and_feature_independence(self):
        a=np.zeros((30,30),np.float32);a[15,15:18]=[3,2,2]
        b,cc=m.blob_features(*inputs(a));saved=copy.deepcopy(b)
        gt=np.zeros_like(a,dtype=np.uint8);gt[15,17]=1
        d,_=m.match_gt(gt,b,cc);r=d['blob_matches'][0]
        self.assertEqual(r['peak_gt_component_id'],0);self.assertFalse(r['is_small_peak'])
        self.assertEqual(r['gt_intersections'][0]['overlap_pixels'],1)
        gt[15,15]=1;d,_=m.match_gt(gt,b,cc)
        self.assertGreater(d['blob_matches'][0]['peak_gt_component_id'],0)
        self.assertTrue(d['blob_matches'][0]['is_small_peak']);self.assertEqual(saved,b)

    def test_GT_small_area_boundary(self):
        a=np.zeros((30,40),np.float32);a[0:14,0:14]=2;a[0:14,20:34]=2;a[14,20]=2
        b,cc=m.blob_features(*inputs(a));d,_=m.match_gt((a>0).astype(np.uint8),b,cc)
        self.assertEqual([(c['area'],c['small']) for c in d['gt_components']],[(196,True),(197,False)])

    def test_zoom_selection(self):
        a=np.zeros((448,448),np.float32);a[200,200]=3
        gt=dict(gt_components=[dict(component_id=1,area=2,small=True,bbox_xyxy=[30,30,32,32]),
                              dict(component_id=2,area=1,small=True,bbox_xyxy=[200,200,201,201])],
                blob_matches=[dict(gt_intersections=[dict(component_id=2,small=True)])])
        z=m.diagnostic_zoom(gt,a);self.assertEqual(z['component_id'],2);self.assertEqual(z['selection'],'first_matched_small_GT')
        gt['blob_matches']=[];self.assertEqual(m.diagnostic_zoom(gt,a)['component_id'],1)
        gt['gt_components']=[];z=m.diagnostic_zoom(gt,a);self.assertIsNone(z['component_id'])
        self.assertEqual(z['bbox_xyxy'],[136,136,265,265])

    def test_synthetic_atlas(self):
        # Smoke-render four synthetic cases, checking fixed page mapping and no overwrite.
        with tempfile.TemporaryDirectory() as temp:
            cases=[]
            for i in range(4):
                a=np.zeros((448,448),np.float32);a[200:202,200:202]=2+i
                rgb=np.zeros((448,448,3),np.uint8);rgb[:,:,i%3]=100
                gt=(a>0).astype(np.uint8)
                meta=dict(representative=dict(image=f'synthetic/{i}',condition='clean',seed=17,lost_observations=1),
                    pixel_threshold_HF=1.,HF_top=.1,HF_max=float(a.max()),zoom=dict(bbox_xyxy=[140,140,268,268]))
                cases.append(dict(rgb=rgb,gt=gt,hf=a,positive=a>1,metadata=meta))
            out=Path(temp)/'atlas';manifest=m.render_atlas(cases,out)
            self.assertEqual(len(manifest),4);self.assertEqual([r['row'] for r in manifest],[1,2,3,4])
            from PIL import Image
            with Image.open(out/'sheet_01.png') as im:self.assertEqual(im.size,(2400,2040))
            with self.assertRaises(FileExistsError):m.render_atlas(cases,out)
            observed=m.thread_observation('synthetic_atlas_complete')
            if observed['linux_task_count'] is not None:self.assertEqual(observed['linux_task_count'],1)


if __name__=='__main__':unittest.main()
