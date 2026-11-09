import os,sys,unittest,tempfile,copy,importlib.util,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,os.environ.get('AB16_SOURCE_ROOT','/Users/kaigeliang/course/y3/cv/project/robustness-next-plan'))
name='scripts.retrieval_evidence.sealed_evaluation'
spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name('sealed_evaluation.py'));ev=importlib.util.module_from_spec(spec);sys.modules[name]=ev;spec.loader.exec_module(ev)
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
import cv2,torch
from threadpoolctl import threadpool_limits
LIMITER=threadpool_limits(limits=1);cv2.setNumThreads(1);torch.set_num_threads(1)

class Budget:
    def __init__(self):self.calls=0
    def check(self):self.calls+=1

class Fixture:
    def __init__(self,path):
        self.path=Path(path);self.gt_calls=[];self.pm_calls=[];self.maps={}
        self.sc=dict(dataset='toy',class_name='object',reference=['r0','r1','r2','r3'],calibration=[f'cal{i:02}' for i in range(20)],test=['normal','defect'],test_normal_count=1,test_anomaly_count=1,expected_assets={})
        self.gt=np.zeros((4,5),bool);self.gt[0,0]=1;self.gt[1,1:3]=1
        self.rows=[];self.index={}
        for role in ('calibration','test'):
            for i,im in enumerate(self.sc[role]):
                label=int(im=='defect');asset=dict(size_wh=[5,4],label=label,mask='defect-mask' if label else None,mask_sha256='a'*64 if label else None)
                self.sc['expected_assets'][im]=asset
                g=np.full((2,3),.05+i*.001 if role=='calibration' else .01)
                if label:g=np.array([[.3,.08,.05],[.06,.04,.02]])
                arrays={a:g.copy() for a in ev.NATIVE};arrays['keep']=np.ones(g.shape,bool)
                file=self.path/(im+'.npz');np.savez(file,**arrays)
                self.index['toy',im]=dict(path=file.name,sha256=ev.sha(file))
                scores={a:ev.top1(g) for a in ev.ARMS}
                for arm in ev.CACHED_PIXEL:
                    pm=ev.gaussian_filter(cv2.resize(g,(5,4),interpolation=cv2.INTER_LINEAR),4)
                    self.maps[im,arm]=pm
                    if arm in ev.PIXEL_READOUT:scores[arm]=ev.top1(pm)
                self.rows.append(dict(dataset='toy',class_name='object',image=im,role=role,scores=scores))
        self.taus={'toy/object':{a:float(np.quantile([r['scores'][a] for r in self.rows if r['role']=='calibration'],.95,method='linear')) for a in ev.ARMS}}
    def validated(self):return [self.sc],self.rows,self.index,self.taus
    def load_gt(self,ds,asset):self.gt_calls.append((ds,asset['mask']));return self.gt.copy()
    def load_pm(self,row,arm):self.pm_calls.append((row['image'],arm));return self.maps[row['image'],arm].copy()

class EvaluationTests(unittest.TestCase):
    def test_complete_engine_exact_metrics_all_normals(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Fixture(tmp);b=Budget();r=ev._evaluate_engine(tmp,f.validated(),f.load_gt,f.load_pm,b)
            self.assertEqual(f.gt_calls,[('toy','defect-mask')]);self.assertEqual(len(r['image_evaluation']),24)
            self.assertEqual(len(r['evaluation']['summary']),12)
            self.assertEqual(r['evaluation']['pixel_checks'][0]['regions'],2)
            self.assertEqual(r['evaluation']['pixel_checks'][0]['negative_pixels'],37)
            labels=np.r_[np.zeros(20,bool),f.gt.ravel()]
            values=np.r_[f.maps['normal',ev.BASE[0]].ravel(),f.maps['defect',ev.BASE[0]].ravel()]
            for row in r['evaluation']['summary']:
                self.assertAlmostEqual(row['pixel_ap'],average_precision_score(labels,values),places=12)
                self.assertAlmostEqual(row['pixel_auroc'],roc_auc_score(labels,values),places=12)
                self.assertEqual((row['fp'],row['fn']),(0,0))
            self.assertFalse(r['evaluation']['gates']['reference_mechanism_pass'])
            self.assertTrue(r['evaluation']['gates']['practical_terms']['per_class_gt_rescues_cover_all_losses'])
            self.assertEqual(r['image_bootstrap']['repeats'],2000)
            for item in r['image_bootstrap']['intervals']:
                for val in item['candidate_minus_comparator'].values():self.assertEqual(val,dict(lower=0.,upper=0.,mean=0.))
            json.dumps(r,allow_nan=False)
            self.assertFalse(list(Path(tmp).glob('_evaluation_work_*')))
    def test_aupro_tie_perfect_reverse_and_area_balance(self):
        y=np.array([1,1,0,0],bool);w=np.full(4,.5)
        self.assertAlmostEqual(ev.aupro30(np.array([2,2,1,1]),y,w),1)
        self.assertAlmostEqual(ev.aupro30(np.ones(4),y,w),.15)
        self.assertAlmostEqual(ev.aupro30(np.array([1,1,2,2]),y,w),0)
        # One-pixel and3-pixel components each get mass.5; not pixel TPR.
        y=np.array([1,1,1,1,0,0],bool);v=np.array([.9,.1,.1,.1,.5,0]);w=np.array([.5,1/6,1/6,1/6,.5,.5])
        self.assertAlmostEqual(ev.aupro30(v,y,w),.5)
    def test_guard_failures_before_GT(self):
        mutations=[lambda f:f.rows.pop(),lambda f:f.rows.append(copy.deepcopy(f.rows[0])),
            lambda f:f.rows[0].update(role='test'),lambda f:f.rows[0]['scores'].update(full=float('nan')),
            lambda f:f.taus['toy/object'].update(full=.99),lambda f:f.index.pop(('toy','normal')),
            lambda f:f.index['toy','normal'].update(sha256='0'*64),
            lambda f:f.rows[-1]['scores'].update(full=.999),
            lambda f:f.sc['expected_assets']['normal'].update(label=1),
            lambda f:f.maps.update({('normal',ev.BASE[0]):np.zeros((1,1))})]
        for mutate in mutations:
            with tempfile.TemporaryDirectory() as tmp:
                f=Fixture(tmp);mutate(f)
                with self.assertRaises((ValueError,KeyError)):ev._evaluate_engine(tmp,f.validated(),f.load_gt,f.load_pm,Budget())
                self.assertEqual(f.gt_calls,[])
    def test_grid_tampering_and_zero_keep_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Fixture(tmp);path=Path(tmp)/'normal.npz'
            with np.load(path) as z:arrays={k:z[k].copy() for k in z.files}
            arrays['keep'][0,0]=False
            np.savez(path,**arrays);f.index['toy','normal']['sha256']=ev.sha(path)
            with self.assertRaisesRegex(ValueError,'outside query keep'):ev._evaluate_engine(tmp,f.validated(),f.load_gt,f.load_pm,Budget())
            self.assertFalse(f.gt_calls)
    def test_real_entry_denied_before_producer_or_GT(self):
        with tempfile.TemporaryDirectory() as tmp:
            def forbidden(*args):raise AssertionError('GT/pixel callback cannot run')
            with self.assertRaises(PermissionError):ev.evaluate_sealed(tmp,forbidden,forbidden,Budget())
            self.assertEqual(list(Path(tmp).iterdir()),[])
    def test_bootstrap_order_invariant_and_signed_count(self):
        rows=[]
        for label in (0,1):
            for i in range(2):
                for arm in ev.ARMS:
                    pred=(1-label) if arm=='full' else label
                    rows.append(dict(dataset='d',class_name='c',image=f'{label}-{i}',label=label,arm=arm,pred=pred))
        a=ev.paired_bootstrap(rows);b=ev.paired_bootstrap(rows[::-1]);self.assertEqual(a,b)
        for r in a['intervals']:
            self.assertEqual(r['candidate_minus_comparator']['fp']['lower'],2)
            self.assertEqual(r['candidate_minus_comparator']['fn']['lower'],2)
            self.assertEqual(r['candidate_minus_comparator']['recall']['lower'],-1)
    def test_gt_protection_does_not_trade_background_rescue_for_loss(self):
        base=[dict(dataset='d',class_name='c',image='a',label=1,pred=0),dict(dataset='d',class_name='c',image='b',label=1,pred=1)]
        candidate=[{**base[0],'pred':1,'gt_supported':False},{**base[1],'pred':0,'gt_supported':True}]
        p=ev.paired_decisions(base,candidate);self.assertFalse(p['GT_protection']);self.assertTrue(p['per_class_FN_protection'])

if __name__=='__main__':unittest.main(verbosity=2)
