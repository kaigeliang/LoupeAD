import sys,os,unittest
from pathlib import Path
from unittest.mock import patch
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,'/Users/kaigeliang/course/y3/cv/project/robustness-next-plan')
from scripts.retrieval_evidence import experiment as ex
class Guards(unittest.TestCase):
    def test_incomplete_seal_rejected_before_scope_read(self):
        seal=dict(status='SEALED_BEFORE_NEW_GT',arms=list(ex.ALL_ARMS),files={},GT_decodes=0,source_contract_sha256='f'*64)
        calls=[]
        def read(p):
            calls.append(str(p))
            if len(calls)>1:raise AssertionError('Must reject missing seal files before scope/GT')
            return seal
        with patch.object(ex.runtime,'read',side_effect=read),patch.object(ex.runtime,'sha',return_value='f'*64):
            with self.assertRaisesRegex(ValueError,'Missing producer seal bindings'):ex.validate_prediction_seal('/tmp/nonexistent-toy')
        self.assertEqual(len(calls),1)
    def test_unauthorized_template_denied_and_context_unchanged(self):
        before=ex.runtime.CONTRACT
        with patch.object(ex.runtime,'read',side_effect=[{},dict(stage='AB016_STAGE_A',execution_permitted=False)]):
            with self.assertRaises(PermissionError):
                with ex.execution_contract('/tmp/ab016-toy-active','workflow'):raise AssertionError('should not enter')
        self.assertEqual(ex.runtime.CONTRACT,before)
    def test_dropped_old_source_binding_rejected(self):
        base=dict(implementation_sources={'old.py':'f'*64},frozen_inputs={})
        active=dict(stage='AB016_STAGE_A',execution_permitted=True,authorization={'user_instruction':'synthetic fixture only'},implementation_sources={},frozen_inputs={})
        with patch.object(ex.runtime,'read',side_effect=[base,active]):
            with self.assertRaisesRegex(RuntimeError,'dropped a frozen binding'):
                with ex.execution_contract('/tmp/ab016-toy-active','workflow'):raise AssertionError('should not enter')
    def test_scoped_contract_restores_on_exception(self):
        before=ex.runtime.CONTRACT
        base=dict(implementation_sources={},frozen_inputs={})
        active=dict(stage='AB016_STAGE_A',execution_permitted=True,authorization={'user_instruction':'synthetic fixture only'},**base)
        template=dict(additional_implementation_sources={},additional_frozen_inputs={})
        with patch.object(ex.runtime,'read',side_effect=[base,active,template]),patch.object(ex.runtime,'permission',return_value=active):
            with self.assertRaisesRegex(RuntimeError,'fixture inner stop'):
                with ex.execution_contract('/tmp/ab016-toy-active','workflow'):
                    self.assertEqual(ex.runtime.CONTRACT,Path('/tmp/ab016-toy-active').resolve())
                    raise RuntimeError('fixture inner stop')
        self.assertEqual(ex.runtime.CONTRACT,before)
if __name__=='__main__':unittest.main(verbosity=2)
