"""CPU-only regressions for explicit export authorization and storage routing."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch
import run_context_normal_export as c


class ExportExecutionTests(unittest.TestCase):
    def fixture(self):
        root=Path(__file__).resolve().parents[2]
        p=c.f.read(root/'research/outputs/context_normal_v1/full_cpu_preflight/protocol.json')
        e=dict(schema='context-normal-export-execution-v1',authorized=True,protocol_sha256='a'*64,
               controller_sha256=c.f.sha(c.__file__),exporter_sha256=c.f.sha(c.f.__file__),helper_sha256=c.f.HELPER_SHA,
               normal_bundle_sha256=p['feature_export']['normal_bundle']['sha256'],
               canonical_normal_bundle=p['feature_export']['normal_bundle']['path'],
               canonical_source_root='/canonical/source',physical_source_root='/physical/source',physical_normal_bundle='/physical/normal/bundle.json',
               encoder_views={'parity':48,'export':15360},preflight_receipt={'path':'/sealed/receipt.json','sha256':'b'*64},
               required_runtime_versions={'numpy':'1.26.4'},gpu_resources=dict(gpu_uuid='GPU-test',batch_size=4,
               max_memory_fraction=.2,max_allocated_bytes=6*1024**3,allow_shared_gpu=True,
               stage_timeout_seconds={'parity':600,'export':7200},cpu_threads=1))
        return p,e

    def test_amendment_changes_only_execution_fields_and_preserves_frozen_protocol(self):
        p,e=self.fixture();before=copy.deepcopy(p)
        config=c.authenticate(e,p,'a'*64,True,True)
        self.assertEqual(p,before);self.assertFalse(p['feature_export']['authorization']['gpu_export'])
        self.assertTrue(config['authorization']['gpu_export'])
        for k,v in p['feature_export'].items():
            if k not in ('authorization','gpu_resources'):self.assertEqual(config[k],v)

    def test_cli_and_sealed_authorization_both_required(self):
        p,e=self.fixture()
        with self.assertRaises(ValueError):c.authenticate(e,p,'a'*64,False,True)
        with self.assertRaises(ValueError):c.authenticate(e,p,'a'*64,True,False)
        e['authorized']=False
        with self.assertRaises(ValueError):c.authenticate(e,p,'a'*64,True,True)

    def test_source_protocol_bundle_and_scope_mismatches_rejected(self):
        p,e=self.fixture()
        for key,value in [('controller_sha256','0'*64),('exporter_sha256','0'*64),('helper_sha256','0'*64),
                          ('protocol_sha256','0'*64),('normal_bundle_sha256','0'*64),
                          ('preflight_receipt',{'path':'relative.json','sha256':'b'*64}),
                          ('canonical_normal_bundle','/wrong'),('encoder_views',{'parity':49,'export':15360})]:
            with self.subTest(key=key),self.assertRaises(ValueError):c.authenticate(dict(e,**{key:value}),p,'a'*64,True,True)

    def test_routing_preserves_logical_plan_and_limits_physical_roots(self):
        p,e=self.fixture();plan={'source_root':e['canonical_source_root'],'normal_bundle':p['feature_export']['normal_bundle']}
        e['plan_sha256']=c.f.digest(plan)
        context={'plan':copy.deepcopy(plan),'normal_path':Path(e['canonical_normal_bundle']),
                 'source_root':Path(e['canonical_source_root']),'allowed':[Path('/old')],'config':p['feature_export']}
        with patch.object(c.f,'load_context',return_value=context),patch.object(c.f,'verify_file') as verify:
            actual=c.context_for(e,Path('/protocol'),'a'*64,Path('/repo'),p['feature_export'])
        self.assertEqual(actual['plan'],plan)
        self.assertEqual(actual['allowed'],[Path(e['physical_source_root'])])
        self.assertEqual(actual['normal_path'],Path(e['physical_normal_bundle']))
        verify.assert_called_once_with(Path(e['physical_normal_bundle']),e['normal_bundle_sha256'])

    def test_parity_rejects_changed_execution_and_storage_mapping(self):
        _,e=self.fixture();prior=dict(execution_sha256='c'*64,execution_controller_sha256=e['controller_sha256'],
            execution_lineage=c.lineage(e,'c'*64),new_encoder_forwards=48)
        c.check_parity_execution(prior,e,'c'*64)
        with self.assertRaises(ValueError):c.check_parity_execution(prior,e,'d'*64)
        with self.assertRaises(ValueError):c.check_parity_execution(prior,dict(e,physical_source_root='/changed'),'c'*64)


if __name__=='__main__':unittest.main()
