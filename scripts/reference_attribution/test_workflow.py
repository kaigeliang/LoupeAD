"""Synthetic full workflow; no real assets or masks."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from . import run

class WorkflowTest(unittest.TestCase):
 def test_end_to_end_and_gate(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);src=root/'input';src.mkdir();(src/'maps').mkdir();out=root/'result'
   d=np.stack([np.full((32,32),x) for x in (.1,.2,.3,.4)]);f=d.min(0);loo=np.stack([np.min(np.delete(d,i,axis=0),axis=0) for i in range(4)]);z=dict(source_distance=d,full=f,loo=loo,keep=np.ones((32,32),bool),winner=np.zeros((32,32),int),margin=np.full((32,32),.1),influence=loo-f)
   imgs=['cal','normal','defect'];records=[]
   for name in imgs:
    p=src/'maps'/f'{name}.npz';np.savez_compressed(p,**z);records.append(dict(dataset='fake',class_name='unit',image=name,role='calibration' if name=='cal' else 'test',scores=[.1,.2,.1,.1,.1],map='maps/'+p.name,top_jaccard=[1]*4,keep_rank_correlation=[1]*4))
   mask=np.zeros((448,448),np.uint8);mask[1:7,1:7]=127;gt=root/'mask.png';cv2.imwrite(str(gt),mask)
   assets={name:{'size_wh':[448,448],'label':int(name=='defect'),'mask':'mask.png' if name=='defect' else None,'mask_sha256':run.sha(gt) if name=='defect' else None} for name in imgs}
   scope=[{'dataset':'fake','class_name':'unit','expected_assets':assets}];thresholds={'fake/unit':{'thresholds':[.15]*5}}
   pairs=[]
   for name in ('normal','defect'):
    for i in range(4):
     for mode in ('own','fixed_k4'):
      pairs.append({'dataset':'fake','class_name':'unit','image':name,'source':i,'threshold_mode':mode,'label':int(name=='defect'),'baseline_pred':0,'loo_pred':int(i==0),'score_increase':.1 if i==0 else 0.})
   run.dump(src/'paired_changes.json',pairs);run.dump(src/'seal.json',{'status':'synthetic'})
   permit=root/'permit.json';run.dump(permit,{'plan':'reference_contribution_attribution_v1','execution_permitted':True,'user_authorization':'synthetic test only','run':str(src),'output':str(out),'runner_sha256':run.sha(run.__file__),'core_sha256':run.sha(run.ROOT/'scripts/reference_attribution/core.py'),'budget':{'cpu_threads':6,'wall_seconds':1800,'max_rss_gib':8,'max_output_gib':1}})
   with patch.object(run,'PAIR_COUNT',16),patch.object(run,'qualify',return_value=({'scope':scope},records,thresholds)),patch.object(run,'gt_path',return_value=gt):
    run.execute(src,out,permit)
   audit=run.read(out/'source_attribution_audit.json');self.assertEqual(audit['images'],3);self.assertEqual(audit['case_rows'],4)
   cases=run.read(out/'source_attribution_casebook/all_exchange_cases.json');self.assertEqual({c['event'] for c in cases},{'rescue','new_fp'});self.assertTrue(any(c['source_patch_attribution'] for c in cases))
   self.assertTrue((out/'normal_control.csv').exists());self.assertTrue((out/'projection_sensitivity.csv').exists())
if __name__=='__main__':unittest.main()
