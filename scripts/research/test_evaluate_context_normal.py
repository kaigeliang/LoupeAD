"""Synthetic regressions for seal-first evaluation and small-defect protection."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock
import evaluate_context_normal as ev


def component(number=1, area=10, hits=2, small=True):
    return dict(component_id=number, area=area, small=small, hits={'HF': hits})


def observation(image, label, components, predictions, seed=17, condition='clean'):
    stats=ev.legacy.component_stats(components)
    return dict(class_name='candle',seed=seed,condition=condition,image=image,label=label,
                components=components,stats=stats,predictions=predictions,baseline=predictions['HF'],
                positive_pixels=sum(c['hits']['HF'] for c in components)+3,
                pixel_positive=True,stratum=ev.legacy.failure_stratum(True,stats['small_hits'],stats['large_hits']))


def synthetic_observations():
    result={}
    for condition in ev.CONDITIONS:
        for image,label,cc,pred in [
            ('normal-a',0,[],dict(HF=True,CenterNormal=True,ContextNormal=False,ShuffledPair=True)),
            ('normal-b',0,[],dict(HF=True,CenterNormal=True,ContextNormal=False,ShuffledPair=True)),
            ('small',1,[component()],dict(HF=True,CenterNormal=False,ContextNormal=True,ShuffledPair=True)),
        ]:
            r=observation(image,label,cc,pred,condition=condition);result[ev.key(r)]=r
    return result


def witness(positive=1):
    if not positive:
        return dict(eligible=False,reason='pixel_positive_empty',cells=[],invalid_cells=[],
                    witness_pixels=0,positive_pixels=0,unmapped_pixels=0,top_cutoff=None)
    return dict(eligible=True,reason='valid',cells=[[0,2,2]],invalid_cells=[],
                witness_pixels=2007,positive_pixels=positive,unmapped_pixels=0,top_cutoff=.5)


def decision_fixture(w=None):
    w=w or witness();rows=[];baseline={};support={a:{(0,2,2):True} for a in ev.NEW_ARMS}
    for seed in ev.SEEDS:
        k=('candle',seed,'clean','opaque');b=dict(HF_score=2.,image_threshold=1.,pixel_threshold=.7,G_HF=True)
        baseline[k]=b
        for arm in ev.ARMS:
            veto=arm!='HF' and w['eligible']
            rows.append(dict(class_name='candle',image_id='opaque',condition='clean',seed=seed,arm=arm,
                **b,V=veto,G_new=not veto,reason='original_HF' if arm=='HF' else ('all_witnesses_supported' if veto else w['reason']),
                HF_map_sha256='a'*64,witness=copy.deepcopy(w),
                witness_sha256=hashlib.sha256(json.dumps(w,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                feature_file_sha256='b'*64,raw_heatmap_unchanged=True,final_binary_map='G_new * original_HF_pixel_mask'))
    return rows,baseline,support


def matched_record(R=.25, C=.25, arm='ContextNormal'):
    donors=[dict(image_id=i,group_id=i,tile=0,row=2,col=2,center_tile=0,center_row=2,center_col=2,
                 d_ctx=C,d_ctr=R,selection_distance=R if arm=='CenterNormal' else C,paired_center_valid=True) for i in ('fit-a','fit-b')]
    return dict(class_name='candle',image_id='opaque',condition='clean',arm=arm,cell=[0,2,2],
                C=None if arm=='CenterNormal' else C,R=R,valid=True,reason='valid',donors=donors,
                supported=True,feature_file_sha256='b'*64)


class EvaluationTests(unittest.TestCase):
    def test_parallel_aggregate_requires_sealed_scheduler_and_complete_partition(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);cls=ev.CLASSES[-1]
            e=dict(scheduler_source_sha256='a'*64,operation='fit',workers=3,new_classes=[cls],
                   reuse_classes={c:{'pin':'test'} for c in ev.CLASSES[:-1]},max_total_rss_bytes=1000,
                   source_sha256={'backend':'b'*64},runtime={'gpu':'test'},protocol_sha256='c'*64)
            (root/'execution.json').write_text(json.dumps(e))
            child=root/'classes'/cls/'receipt.json';child.parent.mkdir(parents=True)
            child.write_text(json.dumps(dict(status='CLASS_FIT_COMPLETE',class_name=cls,
                scheduler_source_sha256=e['scheduler_source_sha256'],source_sha256=e['source_sha256'],
                runtime=e['runtime'],execution_sha256=ev.sha(root/'execution.json'),protocol_sha256=e['protocol_sha256'],
                GT_read=False,test_features_read=False,new_encoder_forwards=0)))
            manifest=dict(workers=3,peak_total_rss_bytes=900,all_children_reaped=True,
                classes={c:dict(kind='reused_completed_class_from_partial_run',**v) for c,v in e['reuse_classes'].items()})
            manifest['classes'][cls]=dict(kind='parallel_class',receipt=str(child),receipt_sha256=ev.sha(child))
            mp=root/'parallel_manifest.json';mp.write_text(json.dumps(manifest))
            receipt=dict(scheduler_source_sha256=e['scheduler_source_sha256'],artifacts={
                'parallel_manifest.json':ev.sha(mp),f'classes/{cls}/receipt.json':ev.sha(child)})
            ev.parallel_fit_lineage(root,e,receipt)
            bad=dict(receipt,scheduler_source_sha256='d'*64)
            with self.assertRaisesRegex(ValueError,'scheduler'):ev.parallel_fit_lineage(root,e,bad)
            manifest['all_children_reaped']=False;mp.write_text(json.dumps(manifest))
            receipt['artifacts']['parallel_manifest.json']=ev.sha(mp)
            with self.assertRaisesRegex(ValueError,'cleanup'):ev.parallel_fit_lineage(root,e,receipt)

    def test_evaluator_amendment_pins_old_and_new_source_without_rewriting_protocol(self):
        protocol = {'evaluation_source_sha256':'a'*64}
        with self.assertRaisesRegex(ValueError,'Frozen evaluator'):
            ev.evaluator_identity(protocol, 'b'*64)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'amendment.json'
            a = dict(schema='context-normal-evaluator-amendment-v1', protocol_sha256='b'*64,
                     prior_evaluator_sha256='a'*64, effective_evaluator_sha256=ev.sha(ev.__file__),
                     scope='qualified_cuda_fit_lineage_only')
            p.write_text(json.dumps(a)); digest = ev.sha(p)
            self.assertEqual(ev.evaluator_identity(protocol, 'b'*64, p, digest), digest)
            with self.assertRaisesRegex(ValueError,'scope/identity'):
                ev.evaluator_identity(protocol, 'c'*64, p, digest)
            a['effective_evaluator_sha256']='d'*64; p.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                ev.evaluator_identity(protocol, 'b'*64, p, digest)
            with self.assertRaisesRegex(ValueError,'scope/identity'):
                ev.evaluator_identity(protocol, 'b'*64, p, ev.sha(p))

    def test_cuda_fit_requires_qualified_same_source_runtime_and_features(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); qualification = root/'qualification'; qualification.mkdir()
            (qualification/'parity.json').write_text('{"status":"PASS"}')
            sources = {'context_normal_gpu.py':'b'*64, 'run_context_normal_gpu.py':'c'*64}
            runtime = dict(torch='test', cuda='test', numpy='test', gpu='test', gpu_uuid='test', tf32=False, cpu_blas_threads=1)
            shared = dict(source_sha256=sources, runtime=runtime, feature_sha256={'normal':'d'*64})
            q = dict(status='CUDA_QUALIFICATION_PASS', protocol_sha256='a'*64, **shared,
                     GT_read=False, test_features_read=False, new_encoder_forwards=0,
                     artifacts={'parity.json':ev.sha(qualification/'parity.json')})
            qp = qualification/'receipt.json'; qp.write_text(json.dumps(q))
            (root/'receipt.json').write_text(json.dumps(shared))
            e = dict(schema='context-normal-cuda-execution-v1', protocol_sha256='a'*64,
                     authorized=True, stage='fit', device='cuda:0', max_wall_seconds=60,
                     max_rss_bytes=1024, max_gpu_reserved_bytes=1024, source_sha256=sources,
                     runtime=shared['runtime'], qualification_receipt={'path':str(qp),'sha256':ev.sha(qp)})
            p = root/'execution.json'; p.write_text(json.dumps(e)); bindings={'execution.json':ev.sha(p)}
            self.assertEqual(ev.execution_profile(root, bindings, 'a'*64, 'fit'), e)
            with self.assertRaisesRegex(ValueError,'scope'):
                ev.execution_profile(root, bindings, 'a'*64, 'predict')
            e['runtime']=dict(runtime, torch='different'); p.write_text(json.dumps(e))
            with self.assertRaisesRegex(ValueError,'lineage'):
                ev.execution_profile(root, bindings, 'a'*64, 'fit')
            e['runtime']=shared['runtime']; p.write_text(json.dumps(e))
            for field in ('feature_sha256', 'source_sha256'):
                wrong = copy.deepcopy(shared); wrong[field] = {'wrong':'e'*64}
                (root/'receipt.json').write_text(json.dumps(wrong))
                with self.assertRaisesRegex(ValueError,'identity|lineage'):
                    ev.execution_profile(root, bindings, 'a'*64, 'fit')
            (root/'receipt.json').write_text(json.dumps(shared))
            q.pop('runtime'); e.pop('runtime'); shared.pop('runtime')
            qp.write_text(json.dumps(q)); e['qualification_receipt']['sha256'] = ev.sha(qp)
            p.write_text(json.dumps(e)); (root/'receipt.json').write_text(json.dumps(shared))
            with self.assertRaisesRegex(ValueError,'runtime'):
                ev.execution_profile(root, bindings, 'a'*64, 'fit')
            q['runtime']=e['runtime']=shared['runtime']=runtime
            qp.write_text(json.dumps(q)); e['qualification_receipt']['sha256']=ev.sha(qp)
            p.write_text(json.dumps(e)); (root/'receipt.json').write_text(json.dumps(shared))
            (qualification/'parity.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                ev.execution_profile(root, bindings, 'a'*64, 'fit')

    def test_execution_profile_requires_authorized_scope_and_lineage(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'execution.json'
            e=dict(schema='context-normal-cpu-execution-v1',protocol_sha256='a'*64,
                   authorized=True,stage='predict',device='cpu',threads=1,max_wall_seconds=60,max_rss_bytes=1024)
            for name in ('export_receipt','parity_receipt','export_preflight_receipt'):
                e[name]={'path':'/sealed/'+name+'.json','sha256':'b'*64}
            p.write_text(json.dumps(e));bindings={'execution.json':ev.sha(p)}
            ev.check_artifacts(td,bindings)
            self.assertEqual(ev.execution_profile(td,bindings,'a'*64,'predict'),e)
            e['authorized']=False;p.write_text(json.dumps(e))
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):ev.check_artifacts(td,bindings)
            with self.assertRaisesRegex(ValueError,'scope'):ev.execution_profile(td,bindings,'a'*64,'predict')
            e['authorized']=True;del e['parity_receipt'];p.write_text(json.dumps(e))
            with self.assertRaisesRegex(ValueError,'lineage'):ev.execution_profile(td,bindings,'a'*64,'predict')

    def test_background_pixel_counts_keep_raw_mask_and_measure_gated_loss(self):
        obs=synthetic_observations();rr=[r for r in obs.values() if r['condition']=='clean']
        hf=ev.binary_pixel_counts(rr,'HF');candidate=ev.binary_pixel_counts(rr,'ContextNormal')
        self.assertEqual(hf['raw_pixel_FP'],9);self.assertEqual(candidate['raw_pixel_FP'],9)
        self.assertEqual(candidate['gated_pixel_FP'],3)
        self.assertEqual(candidate['gated_pixel_TP'],2)
        self.assertEqual(candidate['gated_background_pixel_fpr'],3/(3*448**2-10))
        center=ev.binary_pixel_counts(rr,'CenterNormal')
        self.assertEqual(center['gated_pixel_TP'],0)
        rr[-1]['positive_pixels']=1
        with self.assertRaisesRegex(ValueError,'Inconsistent'):ev.binary_pixel_counts(rr,'HF')

    def test_invalid_match_cannot_claim_support(self):
        m=matched_record();m.update(valid=False,supported=False,C=None,R=None,reason='zero_sector_norm',donors=[])
        self.assertFalse(ev.match_support(m,{},set(),{},{}))
        m['supported']=True
        with self.assertRaisesRegex(ValueError,'abstain'):ev.match_support(m,{},set(),{},{} )

    def test_complete_decision_group_and_veto_algebra(self):
        rows,base,support=decision_fixture()
        result=ev.check_decision_group(rows,base,support,'b'*64)
        self.assertEqual(len(result),3)
        self.assertTrue(all(r['predictions']['HF'] and not r['predictions']['ContextNormal'] for r in result.values()))
        rows[1]['G_new']=True
        with self.assertRaisesRegex(ValueError,'Veto algebra'):ev.check_decision_group(rows,base,support,'b'*64)

    def test_empty_witness_cannot_vacuously_revoke(self):
        rows,base,support=decision_fixture(witness(0))
        result=ev.check_decision_group(rows,base,support,'b'*64)
        self.assertTrue(all(all(r['predictions'].values()) for r in result.values()))
        rows[1]['V']=True;rows[1]['G_new']=False
        with self.assertRaises(ValueError):ev.check_decision_group(rows,base,support,'b'*64)

    def test_same_map_and_original_score_are_strict(self):
        for field,value in [('HF_map_sha256','c'*64),('HF_score',2.0000000001),('raw_heatmap_unchanged',False)]:
            rows,base,support=decision_fixture();rows[2][field]=value
            with self.assertRaises(ValueError):ev.check_decision_group(rows,base,support,'b'*64)

    def test_missing_arm_or_changed_order_rejected(self):
        rows,base,support=decision_fixture()
        with self.assertRaises(ValueError):ev.check_decision_group(rows[:-1],base,support,'b'*64)
        rows[0],rows[1]=rows[1],rows[0]
        with self.assertRaises(ValueError):ev.check_decision_group(rows,base,support,'b'*64)

    def test_match_threshold_tie_accepts_but_next_value_does_not(self):
        m=matched_record();t=dict(t_ctx=.25,t_ctr=.25);groups={'fit-a':'fit-a','fit-b':'fit-b'}
        self.assertTrue(ev.match_support(m,t,set(groups),groups,{}))
        m['R']=.2500000000001
        for d in m['donors']:d['d_ctr']=m['R']
        with self.assertRaisesRegex(ValueError,'Supported flag'):ev.match_support(m,t,set(groups),groups,{})
        m['supported']=False
        self.assertFalse(ev.match_support(m,t,set(groups),groups,{}))

    def test_donor_same_source_or_changed_center_rejected(self):
        m=matched_record();groups={'fit-a':'fit-a','fit-b':'fit-b'}
        m['donors'][1]['group_id']='fit-a'
        with self.assertRaises(ValueError):ev.match_support(m,dict(t_ctx=1.,t_ctr=1.),set(groups),groups,{})
        m=matched_record();m['donors'][0]['center_col']=3
        with self.assertRaisesRegex(ValueError,'Same-position'):ev.match_support(m,dict(t_ctx=1.,t_ctr=1.),set(groups),groups,{})

    def test_gross_small_losses_survive_FP_improvement(self):
        obs=synthetic_observations();selected={('candle',17,'clean','small')}
        result=ev.evaluate_counts(obs,selected,{'small'})
        self.assertEqual(result['gates']['ContextNormal']['status'],'POINT_SCREEN_PASS')
        self.assertEqual(result['gates']['ContextNormal']['FP_removed'],8)
        self.assertEqual(result['gates']['CenterNormal']['status'],'NO_GO')
        self.assertEqual(result['gates']['CenterNormal']['new_small_FN'],4)
        self.assertEqual(result['gates']['CenterNormal']['lost_small_hits'],4)
        self.assertEqual(len(result['lost_small_components']),4)
        cohorts={(r['arm'],r['cohort']):r for r in result['cohorts']}
        self.assertEqual(cohorts['CenterNormal','prior242']['new_FN'],1)
        self.assertEqual(cohorts['CenterNormal','prior64_all_observations']['new_FN'],4)

    def test_old64_protection_is_not_only_selected_observations(self):
        obs=synthetic_observations()
        for r in obs.values():
            if r['image']=='small':r['predictions']['CenterNormal']=r['condition']=='clean'
        result=ev.evaluate_counts(obs,{('candle',17,'clean','small')},{'small'})
        cohorts={(r['arm'],r['cohort']):r for r in result['cohorts']}
        self.assertEqual(cohorts['CenterNormal','prior242']['new_FN'],0)
        self.assertEqual(cohorts['CenterNormal','prior64_all_observations']['new_FN'],3)

    def test_small_versus_mixed_and_zero_denominator(self):
        small=component();large=component(2,area=300,hits=20,small=False)
        r=observation('mixed',1,[small,large],dict.fromkeys(ev.ARMS,True))
        m=ev.legacy.binary_metrics([r],[True])
        self.assertEqual(m['small_images'],1);self.assertEqual(m['only_small_images'],0)
        self.assertIsNone(m['only_small_recall'])
        normal=observation('normal',0,[],dict.fromkeys(ev.ARMS,False))
        self.assertIsNone(ev.legacy.binary_metrics([normal],[False])['small_recall'])

    def test_GT_reader_is_not_called_on_unsealed_or_incomplete_input(self):
        args=SimpleNamespace(output=Path('/nonexistent-context-normal-evaluation-test'),protocol=None,
            protocol_sha256='a'*64,predictions=None,fit_root=None,test_bundle=None,baseline_root=None)
        with mock.patch.object(ev,'authenticate_predictions',side_effect=ValueError('incomplete seal')),mock.patch.object(ev,'legacy_after_seal') as reader:
            with self.assertRaisesRegex(ValueError,'incomplete seal'):ev.evaluate(args)
            reader.assert_not_called()
        with mock.patch.object(ev.legacy,'verify_inputs') as reader:
            with self.assertRaises(ValueError):ev.legacy_after_seal(Path('.'),{})
            reader.assert_not_called()

    def test_bootstrap_stage_is_explicit_and_primary_intervals_correct(self):
        obs=synthetic_observations();result=ev.evaluate_counts(obs,set(),set())
        self.assertEqual(ev.mechanism_status(result,None)['status'],'NOT_ASSESSED_CI_STAGE_REQUIRED')
        intervals=ev.bootstrap(obs,classes=('candle',))
        primary=[r for r in intervals if r['confidence']==.975]
        self.assertEqual(len(primary),2)
        self.assertTrue(all(r['lower']==r['upper']==-1. for r in primary))
        self.assertEqual(ev.mechanism_status(result,intervals)['status'],'DEVELOPMENT_PARETO_SCREEN_PASS')


if __name__=='__main__': unittest.main()
