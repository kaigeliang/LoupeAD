"""Negative entry/sealing regressions; no real GT, encoder or optimizer."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest

from . import runtime
from .experiment import ALL_ARMS,execution_contract,run_stage_a,validate_prediction_seal


class ExecutionGuardTests(unittest.TestCase):
    def test_source_manifest_identity_checked_before_GPU(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'toy_source.json';source.write_text('{}')
            c=dict(stageB_or_full=False,auxiliary_manifest=str(source),auxiliary_manifest_sha256='wrong')
            with patch('scripts.retrieval_evidence.experiment.execution_contract',return_value=nullcontext(c)), \
                 patch('scripts.retrieval_evidence.experiment.configure_execution') as configure:
                with self.assertRaisesRegex(RuntimeError,'Auxiliary source manifest'):
                    run_stage_a('/synthetic/mock/contract')
                configure.assert_not_called()

    def test_implementation_is_not_execution_authorization(self):
        with self.assertRaises(PermissionError):
            with execution_contract(runtime.CONTRACT,'workflow'):pass

    def test_shipped_experiment_template_denies_before_output(self):
        template=runtime.RESULT/'experiment_template.json'
        self.assertFalse(runtime.read(template)['execution_permitted'])
        before=runtime.CONTRACT
        with self.assertRaises(PermissionError):run_stage_a(template)
        self.assertEqual(runtime.CONTRACT,before)

    def test_execution_cannot_drop_core_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'toy_contract.json'
            p.write_text(json.dumps(dict(stage='AB016_STAGE_A',execution_permitted=True,
                         authorization={'user_instruction':'synthetic guard test; not an actual run'},
                         frozen_inputs={},implementation_sources={})))
            before=runtime.CONTRACT
            with self.assertRaisesRegex(RuntimeError,'dropped a frozen binding'):
                with execution_contract(p,'workflow'):pass
            self.assertEqual(runtime.CONTRACT,before)

    def test_execution_must_bind_reviewed_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=runtime.read(runtime.CONTRACT)
            c.update(stage='AB016_STAGE_A',execution_permitted=True,
                     authorization={'user_instruction':'synthetic guard only'},template_sha256='wrong')
            p=Path(tmp)/'toy_contract.json';p.write_text(json.dumps(c))
            with self.assertRaisesRegex(RuntimeError,'bind the reviewed experiment template'):
                with execution_contract(p,'workflow'):pass

    def test_score_seal_requires_all_metadata_before_reading_GT(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            seal=dict(status='SEALED_BEFORE_NEW_GT',arms=list(ALL_ARMS),files={},
                      GT_decodes=0,source_contract_sha256=runtime.sha(runtime.CONTRACT))
            (out/'score_seal.json').write_text(json.dumps(seal))
            with self.assertRaisesRegex(ValueError,'Missing producer seal'):
                validate_prediction_seal(out)


if __name__=='__main__':unittest.main()
