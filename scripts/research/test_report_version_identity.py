"""Regression coverage for distinguishing tracked reports from legacy local snapshots."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import validate_course_review as validator


class ReportVersionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'report').mkdir()
        files = {'report/main.tex': b'new main', 'report/preamble.tex': b'new preamble'}
        for name, content in files.items():
            (self.root / name).write_bytes(content)
        self.manifest = self.root / validator.REPORT_VERSION_MANIFEST
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text(json.dumps({'files': {name: hashlib.sha256(v).hexdigest() for name, v in files.items()}}))
        pin = patch.object(validator, 'REPORT_VERSION_SHA256', validator.digest(self.manifest))
        pin.start()
        self.addCleanup(pin.stop)

    def test_complete_exact_version(self):
        self.assertEqual(len(validator.validate_report_version(self.root)), 2)

    def test_report_mutation_rejected(self):
        (self.root / 'report/main.tex').write_text('changed')
        with self.assertRaises(AssertionError): validator.validate_report_version(self.root)

    def test_mixed_legacy_version_rejected(self):
        (self.root / 'report/preamble.tex').write_text('legacy preamble')
        with self.assertRaises(AssertionError): validator.validate_report_version(self.root)

    def test_missing_one_file_rejected(self):
        (self.root / 'report/main.tex').unlink()
        with self.assertRaises(AssertionError): validator.validate_report_version(self.root)

    def test_missing_all_report_files_rejected(self):
        for path in (self.root / 'report').iterdir(): path.unlink()
        with self.assertRaises(AssertionError): validator.validate_report_version(self.root)

    def test_changed_manifest_rejected(self):
        self.manifest.write_text('{"files": {}}')
        with self.assertRaises(AssertionError): validator.validate_report_version(self.root)

    def test_missing_manifest_rejected(self):
        self.manifest.unlink()
        with self.assertRaises(AssertionError): validator.validate_report_version(self.root)
