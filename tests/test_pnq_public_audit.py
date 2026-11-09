"""Regression contracts for PNQ data qualification, no model or masks."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image

spec = importlib.util.spec_from_file_location('pnq', Path(__file__).parents[1] / 'scripts/research/audit_pnq_public.py')
pnq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pnq)


class QualificationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'data'

    def image(self, name, value=10):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (4, 4), (value, value, value)).save(p)
        return p

    def run_audit(self, evidence=None):
        path = None
        if evidence is not None:
            path = self.base / 'evidence.json'
            path.write_text(json.dumps(evidence))
        return pnq.audit(self.root, path, self.base / 'out')

    def test_missing_data_fails_closed(self):
        result = self.run_audit()
        self.assertEqual(result['status'], 'BLOCKED_DATA_UNAVAILABLE')
        self.assertEqual(result['gate_1'], 'NOT_PASSED')

    def test_filenames_never_prove_pairs(self):
        self.image('can/train/good/001_regular.png')
        self.image('can/train/good/001_shift.png', 20)
        result = self.run_audit()
        self.assertEqual(result['pair_candidate_groups'], 0)
        self.assertEqual(result['normal_decoded'], 2)

    def evidence(self, name, lighting, role='nuisance_fit'):
        return dict(image_path=name, image_sha256=pnq.digest(self.root / name),
                    scene_id='scene1', object_id='object1', view_id='front', lighting_id=lighting,
                    identity_source='official:metadata#sample1', normal_source='official:labels#sample1',
                    lighting_source='official:lights#sample1', geometry_source='review:registration#sample1',
                    normal_or_anomaly='normal', registration_status='VERIFIED', role=role)

    def test_candidate_requires_review_and_group_leakage_rejected(self):
        a, b = 'can/test_public/good/a.png', 'can/test_public/good/b.png'
        self.image(a)
        self.image(b, 20)
        result = self.run_audit([self.evidence(a, 'regular'), self.evidence(b, 'shift', 'evaluation')])
        self.assertEqual(result['pair_candidate_groups'], 1)
        self.assertEqual(result['status'], 'FAILED_INTEGRITY')
        self.assertEqual(result['gate_1'], 'NOT_PASSED')

    def test_unknown_private_never_decoded_as_normal(self):
        a = 'can/test_private/001.png'
        self.image(a)
        result = self.run_audit([self.evidence(a, 'regular')])
        self.assertEqual(result['normal_decoded'], 0)
        self.assertEqual(result['status'], 'FAILED_INTEGRITY')

    def test_same_rgb_cross_role_rejected(self):
        a, b = 'can/train/good/a.png', 'can/validation/good/b.png'
        self.image(a)
        self.image(b)
        ea, eb = self.evidence(a, 'a', 'reference'), self.evidence(b, 'b', 'calibration')
        eb.update(object_id='object2', scene_id='scene2')
        result = self.run_audit([ea, eb])
        self.assertTrue(any('duplicate leakage' in e for e in result['errors']))

    def test_wrong_evidence_hash_never_qualifies_normal(self):
        a = 'can/test_public/good/a.png'
        self.image(a)
        evidence = self.evidence(a, 'regular')
        evidence['image_sha256'] = '0' * 64
        result = self.run_audit([evidence])
        self.assertEqual(result['status'], 'FAILED_INTEGRITY')
        self.assertEqual(result['normal_decoded'], 0)
        self.assertEqual(result['pair_candidate_groups'], 0)

    def test_existing_output_preserved(self):
        out = self.base / 'out'
        out.mkdir()
        with self.assertRaises(ValueError):
            pnq.audit(self.root, None, out)


if __name__ == '__main__':
    unittest.main()
