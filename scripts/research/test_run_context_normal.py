"""Behavioral checks for the prepared runner; no real data or model execution."""
import gzip
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import run_context_normal as r


class RunnerTests(unittest.TestCase):
    def test_export_lineage_accepts_matching_chain_and_rejects_bound_inconsistencies(self):
        """Receipt hashes alone must not make inconsistent producer data usable."""
        for variant in ('valid', 'runtime', 'cohort', 'normal_payload'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                manifest = {'classes': {c: {'normal_fit': [c+'/n0', c+'/n1'], 'test': [c+'/t0']}
                                        for c in r.CLASSES}}
                ids = [i for c in r.CLASSES for i in manifest['classes'][c]['normal_fit']]
                test_ids = [i for c in r.CLASSES for i in manifest['classes'][c]['test']]
                protocol = {'normal_bundle_sha256': 'normal',
                            'source_image_sha256': {i:'rgb-'+i for i in ids+test_ids},
                            'feature_export': {'exporter_sha256': 'exporter'}}
                normal_rows = [{'image_id':i, 'source_image_file_sha256':'rgb-'+i,
                                'baseline_H':{'payload_sha256':'payload-'+i}} for i in ids]
                test_rows = [{'image_id':i, 'class_name':c, 'condition':d,
                              'source_image_file_sha256':'rgb-'+i}
                             for c in r.CLASSES for i in manifest['classes'][c]['test'] for d in r.CONDITIONS]
                if variant == 'cohort': test_rows.pop()
                pref_dir, parity_dir, export_dir = (root/x for x in ('preflight','parity','export'))
                for d in (pref_dir, parity_dir, export_dir): d.mkdir()
                pre = {'protocol_sha256':'protocol', 'plan_sha256':'plan',
                       'normal_bundle':{'sha256':'normal'}, 'images':test_rows, 'parity_images':normal_rows}
                r.write(pref_dir/'preflight_manifest.json', pre)
                common = {'protocol_sha256':'protocol','exporter_sha256':'exporter','plan_sha256':'plan',
                          'preflight_manifest_sha256':r.sha(pref_dir/'preflight_manifest.json')}
                r.write(pref_dir/'receipt.json', dict(common,status='PREFLIGHT_PASS'))
                result = {'status':'PASS_PARITY','atol':2e-5,'rtol':0,'encoder_views':48,
                          'images':[{'image_id':i,'max_abs_error':0.,
                                     'baseline_payload_sha256':'payload-'+i} for i in ids]}
                if variant == 'normal_payload': result['images'][0]['baseline_payload_sha256'] = 'wrong'
                r.write(parity_dir/'parity.json',result)
                r.write(parity_dir/'receipt.json',dict(common,status='PASS_PARITY',
                    preflight_receipt_sha256=r.sha(pref_dir/'receipt.json'),
                    parity_sha256=r.sha(parity_dir/'parity.json'),runtime_versions={'numpy':'1.26.4'}))
                runtime = {'numpy':'2.4.6' if variant=='runtime' else '1.26.4'}
                r.write(export_dir/'bundle.json',{'lineage':{'runtime_versions':runtime}})
                r.write(export_dir/'receipt.json',dict(common,status='EXPORT_COMPLETE',
                    preflight_receipt_sha256=r.sha(pref_dir/'receipt.json'),
                    parity_receipt_sha256=r.sha(parity_dir/'receipt.json'),
                    bundle_sha256=r.sha(export_dir/'bundle.json'),runtime_versions=runtime))
                execution = {k:{'path':str(d/'receipt.json'),'sha256':r.sha(d/'receipt.json')}
                             for k,d in [('export_receipt',export_dir),('parity_receipt',parity_dir),
                                         ('export_preflight_receipt',pref_dir)]}
                if variant == 'valid':
                    self.assertEqual(len(r.authenticate_export(execution,protocol,'protocol',
                                     export_dir/'bundle.json',manifest)),3)
                else:
                    with self.assertRaisesRegex(ValueError, {'runtime':'runtime', 'cohort':'cohort',
                                                            'normal_payload':'baseline feature'}[variant]):
                        r.authenticate_export(execution,protocol,'protocol',export_dir/'bundle.json',manifest)

    def test_nested_quantile_is_equal_image_not_pooled(self):
        self.assertEqual(r.q95([0]*49+[100]), 0)
        result = types.SimpleNamespace(valid=np.array([True,False,True]), R=np.array([.1,100.,.2]),
                                       C=np.array([.3,100.,.4]), reasons=['valid','zero_sector_norm','valid'])
        self.assertEqual(r.fit_pair_quantiles(result), {'t_ctr':.2,'t_ctx':.4,'valid_queries':2,'invalid_queries':1})
        result.reasons[1]='nonfinite_computation'
        with self.assertRaisesRegex(ValueError,'qualification'): r.fit_pair_quantiles(result)

    def test_center_control_ignores_context_threshold_only(self):
        x=types.SimpleNamespace(valid=np.array([True,True,False]),R=np.array([.2,.3,0]),C=np.array([2.,.1,0]))
        np.testing.assert_equal(r.supported(x,dict(t_ctr=.2,t_ctx=.5)),[False,False,False])
        np.testing.assert_equal(r.supported(x,dict(t_ctr=.2,t_ctx=None),True),[True,False,False])

    def test_hf_readout_keeps_max_and_top(self):
        raw=np.zeros((3,448,448),np.float32);raw[0,100,100]=4;raw[1,100,100]=2
        p={'scales':{'W':{'iqr':2.},'H':{'iqr':1.}},'arms':{'HiFusion':{
            'top':{'median':0.,'iqr':1.},'max':{'median':.5,'iqr':.5},'threshold':2.}}}
        hf,s=r.hf_map_and_score(raw,p)
        self.assertEqual(hf[100,100],2.);self.assertEqual(s,3.)

    def test_nominal_geometry_matches_half_open_rounding(self):
        self.assertEqual(r.canvas_boxes([1342,1118]),[(0,0,256,256),(192,0,448,256),(0,192,256,448),(192,192,448,448)])

    def test_baseline_group_rejects_self_signed_wrong_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'groups/candle_s17';p.mkdir(parents=True)
            r.write(p/'score_receipt.json',dict(status='SCORES_SEALED'))
            r.write(root/'score_receipt.json',dict(status='SCORES_SEALED',groups={'candle_s17':{
                'receipt':'groups/candle_s17/score_receipt.json','sha256':'0'*64}}))
            protocol={'baseline_metadata_sha256':{'score_receipt.json':r.sha(root/'score_receipt.json')}}
            with self.assertRaisesRegex(ValueError,'not bound'):
                r.baseline_group(root,'candle',17,{},None,protocol)

    def test_features_reject_wrong_producer_before_payload(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m={'classes':{}};rows=[];rgb={}
            for c in r.CLASSES:
                ids=[f'{c}/fit/{i}' for i in range(50)]
                m['classes'][c]={'normal_fit':ids,'test':[]}
                for i in ids:
                    rgb[i]='a'*64;rows.append(dict(image_id=i,class_name=c,role='normal_fit',condition='clean',source_image_file_sha256=rgb[i]))
            r.write(root/'normal.json',dict(schema='crop-feature-bundle-v1',weight_sha256='w',images=rows))
            r.write(root/'test.json',dict(schema='context-normal-H-bundle-v1',weight_sha256='w',source_protocol_sha256='old',
                protocol_sha256='wrong',exporter_sha256='bad',source_code_sha256={},images=[]))
            p=dict(normal_bundle_sha256=r.sha(root/'normal.json'),weight_sha256='w',source_image_sha256=rgb,
                known_source_groups={},baseline_metadata_sha256={'protocol.json':'old'},
                feature_export={'exporter_sha256':'good'},test_feature_source_code_sha256={})
            with self.assertRaisesRegex(ValueError,'exporter/protocol'):
                r.Features(root/'normal.json',p,m,root/'test.json','new')

    def test_export_chain_required_before_any_prediction(self):
        with self.assertRaisesRegex(ValueError,'missing export lineage pin'):
            r.authenticate_export({}, {}, 'hash', '/missing/bundle', {})

    def test_cpu_execution_requires_explicit_authorization(self):
        x=dict(schema='context-normal-cpu-execution-v1',protocol_sha256='abc',authorized=False,stage='fit')
        with self.assertRaisesRegex(ValueError,'NOT_AUTHORIZED'):
            r.Guard(x,'abc','fit')

    def test_four_arm_end_to_end_retains_original_and_vetoes_supported(self):
        """Tiny sealed-prediction path, original-score parity and all witnesses included."""
        cls,image='toy','opaque-id';fit_ids=[f'normal{i:02}' for i in range(50)]
        m={'classes':{cls:{'test':[image],'normal_fit':fit_ids,'normal_threshold':fit_ids}}}
        grid=np.zeros((4,32,32,384),np.float32);grid[...,0]=1
        tokens=r.core.describe_tokens(grid)
        donors=[r.core.DonorImage('d1','g1',tokens,np.arange(3136)),r.core.DonorImage('d2','g2',tokens,np.arange(3136))]
        hf=np.zeros((448,448),np.float32);hf[30:76,30:76]=1
        raw=np.stack([hf,hf,hf]);normal=np.full((3,448,448),.5,np.float32)
        maps=[raw]+[normal]*50
        lookup={('test','clean',image):(0,1.)}
        lookup.update({('normal_threshold','clean',i):(n+1,.5) for n,i in enumerate(fit_ids)})
        params={'scales':{'W':{'iqr':1.},'H':{'iqr':1.}},'arms':{'HiFusion':{
            'top':{'median':0.,'iqr':1.},'max':{'median':0.,'iqr':1.},'threshold':.8}}}
        threshold={cls:{'arms':{a:dict(t_ctr=0.,t_ctx=None if a=='CenterNormal' else 0.) for a in r.ARMS[1:]}}}
        feat=types.SimpleNamespace(tests={(cls,image,'clean'):dict(native_wh=[448,448],canvas_boxes=[list(b) for b in r.canvas_boxes([448,448])],
            H={'sha256':'h'})},load=lambda *a,**kw:grid,verified={},test_bundle_sha='test')
        guard=types.SimpleNamespace(check=lambda:None,samples=[],start=r.time.monotonic())
        protocol={'pixel_thresholds':{'values':{cls+'_s17':{'HF':.5}}},'normal_bundle_sha256':'normal'}
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'out';out.mkdir();fr=Path(d)/'fit';fr.mkdir();r.write(fr/'receipt.json',{})
            with patch.object(r,'CLASSES',(cls,)),patch.object(r,'SEEDS',(17,)),patch.object(r,'CONDITIONS',('clean',)),\
                 patch.object(r,'load_fit',return_value=(threshold,{})),patch.object(r,'donors_for',return_value=donors),\
                 patch.object(r,'baseline_group',return_value=(maps,lookup,params)):
                r.predict(protocol,m,feat,out,guard,'p',Path(d),fr)
            with gzip.open(out/'decisions.jsonl.gz','rt') as f:rows=[json.loads(s) for s in f]
            self.assertEqual(len(rows),4);self.assertEqual(rows[0]['arm'],'HF');self.assertTrue(rows[0]['G_new'])
            self.assertTrue(all(x['V'] and not x['G_new'] for x in rows[1:]))
            self.assertTrue(all(x['witness']['witness_pixels']==2116 for x in rows))
            self.assertFalse(r.read(out/'receipt.json')['GT_read'])


if __name__=='__main__':unittest.main()
