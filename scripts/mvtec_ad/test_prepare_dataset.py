"""Small synthetic CPU fixtures; never imports or evaluates a model."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_dataset as prep


def png(number, size=(7, 5), mask=False, metadata=None):
    if mask:
        image = Image.new('L', size, 0)
        image.putpixel((1, 1), 255)
    else:
        # Unique lossless RGB images, including all three role partitions.
        image = Image.new('RGB', size, (number % 256, number // 256, 23))
        image.putpixel((0, 0), (71, number % 256, number // 256))
    target = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if metadata is not None:
        info.add_text('fixture', metadata)
    image.save(target, format='PNG', pnginfo=info)
    return target.getvalue()


def fixture_files():
    files = {'toothbrush/train/good/%03d.png' % i: png(i) for i in range(60)}
    files['toothbrush/test/good/000.png'] = png(100)
    files['toothbrush/test/defective/000.png'] = png(101)
    files['toothbrush/ground_truth/defective/000_mask.png'] = png(0, mask=True)
    files['readme.txt'] = b'Synthetic fixture only.\n'
    return files


def fixture_protocol():
    return {'dataset': 'mvtec_ad', 'fixture_only': True, 'classes': ['toothbrush'],
            'partition_seed': 20261025, 'calibration_per_class': 20,
            'validation_per_class': 10, 'shots': [1, 2, 4, 8], 'seeds': [17, 29, 43],
            'expected_counts': {'toothbrush': {'train_good': 60, 'test_good': 1, 'test_anomaly': 1}}}


def write_archive(path, files, prefix='', extras=(), mode='w:gz'):
    with tarfile.open(path, mode) as tar:
        for name, value in files.items():
            member = tarfile.TarInfo(prefix + name)
            member.size = len(value)
            tar.addfile(member, io.BytesIO(value))
        for member, value in extras:
            tar.addfile(member, io.BytesIO(value) if value is not None else None)


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.archive = self.root / 'fixture.tar.gz'
        self.protocol = self.root / 'protocol.json'
        self.data = self.root / 'data'
        self.out = self.root / 'out'
        self.protocol.write_text(json.dumps(fixture_protocol()), encoding='utf-8')

    def tearDown(self):
        self.temp.cleanup()

    def run_fixture(self, files=None, out=None, extras=(), protocol=None, prefix='', mode='w:gz'):
        if protocol is not None:
            self.protocol.write_text(json.dumps(protocol), encoding='utf-8')
        write_archive(self.archive, fixture_files() if files is None else files, prefix, extras, mode)
        return prep.prepare(self.archive, self.data, out or self.out, self.protocol, True)

    def failed_receipt(self, text):
        receipt = json.loads((self.out / 'audit.json').read_text())
        self.assertEqual(receipt['status'], 'FAILED')
        self.assertIn(text, receipt['error']['message'])
        self.assertFalse((self.out / 'manifest.json').exists())

    def test_toothbrush60_roles_nested_references_and_schema(self):
        receipt = self.run_fixture()
        manifest = json.loads((self.out / 'manifest.json').read_text())
        c = manifest['classes']['toothbrush']
        self.assertEqual([len(c[k]) for k in ('train', 'calibration', 'validation', 'test')], [30, 20, 10, 2])
        self.assertEqual(len(set(c['train'] + c['calibration'] + c['validation'])), 60)
        # Independent specification replay, not the production order_key helper.
        train = sorted(p for p in fixture_files() if '/train/good/' in p)
        ranked = sorted(train, key=lambda p: (hashlib.sha256(
            ('mvtec-ad-normal-partition-v1\x0020261025\x00toothbrush\x00' + p).encode()).hexdigest(), p))
        self.assertEqual(c['calibration'], sorted(ranked[:20]))
        self.assertEqual(c['validation'], sorted(ranked[20:30]))
        self.assertEqual(c['train'], sorted(ranked[30:]))
        for seed in (17, 29, 43):
            refs = c['references'][str(seed)]
            independent = sorted(c['train'], key=lambda p: (hashlib.sha256(
                ('mvtec-ad-reference-v1\x00' + str(seed) + '\x00toothbrush\x00' + p).encode()).hexdigest(), p))
            for k in (1, 2, 4, 8):
                self.assertEqual(refs[str(k)], independent[:k])
                self.assertTrue(set(refs[str(k)]) <= set(c['train']))
        self.assertEqual(len({tuple(sorted(c['references'][str(s)]['8'])) for s in (17, 29, 43)}), 3)
        self.assertEqual(receipt['image_count'], 62)
        self.assertEqual(receipt['mask_count'], 1)
        self.assertEqual(receipt['status'], 'FIXTURE_ONLY')
        self.assertEqual(receipt['review_status'], 'INDEPENDENT_REVIEW_NOT_RUN')
        self.assertFalse((self.out / 'review_receipt.json').exists())
        for s in manifest['samples']:
            self.assertEqual(s['sample_id'], hashlib.sha256(s['image'].encode()).hexdigest()[:20])
            self.assertEqual(s['image_audit']['size_wh'], [7, 5])
            self.assertEqual(s['image_audit']['mode'], 'RGB')
            self.assertEqual(s['image_audit']['sha256'], hashlib.sha256(fixture_files()[s['image']]).hexdigest())
            self.assertEqual(len(s['image_audit']['decoded_sha256']), 64)

    def test_archive_order_and_test_content_do_not_select_roles(self):
        self.run_fixture()
        before = json.loads((self.out / 'manifest.json').read_text())['classes']
        files = dict(reversed(list(fixture_files().items())))
        files['toothbrush/test/defective/000.png'] = png(102)
        # Separate data roots since differing existing bytes must never be overwritten.
        self.data = self.root / 'data-second'
        self.run_fixture(files, out=self.root / 'second')
        after = json.loads((self.root / 'second/manifest.json').read_text())['classes']
        self.assertEqual(before, after)

    def test_xz_and_explicit_outer_prefix(self):
        protocol = fixture_protocol()
        protocol['archive_prefix'] = 'mvtec'
        result = self.run_fixture(prefix='mvtec/', protocol=protocol, mode='w:xz')
        self.assertEqual(result['image_count'], 62)
        self.assertTrue((self.data / 'toothbrush/train/good/000.png').is_file())

    def test_unsafe_archives_fail_before_any_data_write(self):
        for name, kind in (('/absolute.txt', tarfile.REGTYPE), ('../escape.txt', tarfile.REGTYPE),
                           ('x/../../escape.txt', tarfile.REGTYPE), ('C:/drive.txt', tarfile.REGTYPE),
                           ('x\\escape.txt', tarfile.REGTYPE), ('linked', tarfile.SYMTYPE),
                           ('hardlinked', tarfile.LNKTYPE), ('device', tarfile.CHRTYPE),
                           ('pipe', tarfile.FIFOTYPE)):
            with self.subTest(name=name):
                self.out = self.root / ('failure-' + str(len(list(self.root.iterdir()))))
                info = tarfile.TarInfo(name)
                info.type = kind
                info.linkname = '../outside'
                with self.assertRaises(prep.AuditError):
                    self.run_fixture(extras=[(info, None)])
                self.assertFalse(self.data.exists())
                self.assertEqual(json.loads((self.out / 'audit.json').read_text())['status'], 'FAILED')

    def test_duplicate_archive_members_rejected(self):
        for name in ('readme.txt', './readme.txt'):
            with self.subTest(name=name):
                self.out = self.root / ('duplicate-' + str(len(list(self.root.iterdir()))))
                info = tarfile.TarInfo(name)
                info.size = 1
                with self.assertRaisesRegex(prep.AuditError, 'Duplicate archive'):
                    self.run_fixture(extras=[(info, b'x')])
                self.assertFalse(self.data.exists())

    def test_missing_orphan_corrupt_nonbinary_empty_and_geometry_masks(self):
        mask = 'toothbrush/ground_truth/defective/000_mask.png'
        bad_cases = {}
        files = fixture_files(); files.pop(mask); bad_cases['Missing/orphan'] = files
        files = fixture_files(); files['toothbrush/ground_truth/defective/001_mask.png'] = png(0, mask=True)
        bad_cases['orphan='] = files
        files = fixture_files(); files[mask] = b'not a png'; bad_cases['Cannot decode'] = files
        files = fixture_files(); files[mask] = png(0, size=(8, 5), mask=True); bad_cases['geometry mismatch'] = files
        for value, message in ((127, 'Nonbinary'), (0, 'Empty anomaly')):
            target = io.BytesIO(); Image.new('L', (7, 5), value).save(target, format='PNG')
            files = fixture_files(); files[mask] = target.getvalue(); bad_cases[message] = files
        for message, files in bad_cases.items():
            with self.subTest(message=message):
                self.out = self.root / ('mask-' + str(len(list(self.root.iterdir()))))
                self.data = self.root / ('data-' + str(len(list(self.root.iterdir()))))
                with self.assertRaisesRegex(prep.AuditError, message):
                    self.run_fixture(files)
                self.failed_receipt(message)

    def test_corrupt_image(self):
        files = fixture_files(); files['toothbrush/train/good/001.png'] = b'corrupt'
        with self.assertRaisesRegex(prep.AuditError, 'Cannot decode'):
            self.run_fixture(files)
        self.failed_receipt('Cannot decode')

    def test_encoded_cross_official_split_leakage(self):
        files = fixture_files(); files['toothbrush/test/good/000.png'] = files['toothbrush/train/good/000.png']
        with self.assertRaisesRegex(prep.AuditError, 'Duplicate/leakage encoded'):
            self.run_fixture(files)
        self.failed_receipt('Duplicate/leakage encoded')

    def test_decoded_cross_role_leakage_with_different_png_bytes(self):
        files = fixture_files()
        # Independent role ordering chooses one fit and one calibration path.
        train = sorted((p for p in files if '/train/' in p), key=lambda p: hashlib.sha256(
            ('mvtec-ad-normal-partition-v1\x0020261025\x00toothbrush\x00' + p).encode()).hexdigest())
        cal, fit = train[0], train[-1]
        index = int(Path(cal).stem)
        files[fit] = png(index, metadata='same pixels, distinct encoded PNG bytes')
        self.assertNotEqual(files[cal], files[fit])
        with self.assertRaisesRegex(prep.AuditError, 'Duplicate/leakage decoded'):
            self.run_fixture(files)
        self.failed_receipt('Duplicate/leakage decoded')
        message = json.loads((self.out / 'audit.json').read_text())['error']['message']
        self.assertIn('[calibration]', message)
        self.assertIn('[train]', message)

    def test_identical_existing_bytes_reusable_but_outputs_not_overwritten(self):
        first = self.run_fixture()
        second = prep.prepare(self.archive, self.data, self.root / 'second', self.protocol, True)
        self.assertEqual(first['manifest_sha256'], second['manifest_sha256'])
        self.assertEqual(second['extraction']['written_files'], 0)
        self.assertEqual(second['extraction']['reused_identical_files'], len(fixture_files()))
        before = (self.out / 'audit.json').read_bytes()
        with self.assertRaises(FileExistsError):
            prep.prepare(self.archive, self.data, self.out, self.protocol, True)
        self.assertEqual((self.out / 'audit.json').read_bytes(), before)

    def test_different_existing_bytes_refused_before_new_files(self):
        target = self.data / 'toothbrush/train/good/000.png'
        target.parent.mkdir(parents=True)
        target.write_bytes(b'preserve me')
        with self.assertRaisesRegex(prep.AuditError, 'Existing bytes differ'):
            self.run_fixture()
        self.assertEqual(target.read_bytes(), b'preserve me')
        self.assertEqual(len(list(self.data.rglob('*.*'))), 1)
        self.failed_receipt('refusing overwrite')

    def test_existing_symlink_and_unlisted_file_refused(self):
        self.data.mkdir()
        (self.data / 'toothbrush').symlink_to(self.root / 'elsewhere', target_is_directory=True)
        with self.assertRaisesRegex(prep.AuditError, 'Symlink'):
            self.run_fixture()
        (self.data / 'toothbrush').unlink()
        (self.data / 'unlisted.txt').write_text('keep')
        self.out = self.root / 'unlisted-out'
        with self.assertRaisesRegex(prep.AuditError, 'absent from archive'):
            self.run_fixture()
        self.assertEqual((self.data / 'unlisted.txt').read_text(), 'keep')

    def test_counts_and_archive_hash_must_match(self):
        p = fixture_protocol(); p['expected_counts']['toothbrush']['train_good'] = 59
        with self.assertRaisesRegex(prep.AuditError, 'count mismatch'):
            self.run_fixture(protocol=p)
        self.out = self.root / 'hash-out'
        p = fixture_protocol(); p['archive_sha256'] = '0' * 64
        with self.assertRaisesRegex(prep.AuditError, 'SHA256 mismatch'):
            self.run_fixture(protocol=p)

    def test_fixture_flag_cannot_silently_weaken_formal_protocol(self):
        with self.assertRaisesRegex(prep.AuditError, 'explicit together'):
            prep.load_protocol(self.protocol, False)
        p = fixture_protocol(); p.pop('fixture_only')
        self.protocol.write_text(json.dumps(p))
        with self.assertRaisesRegex(prep.AuditError, 'all 15'):
            prep.load_protocol(self.protocol, False)
        p = fixture_protocol(); p['calibration_per_class'] = 1
        self.protocol.write_text(json.dumps(p))
        with self.assertRaisesRegex(prep.AuditError, 'freeze calibration'):
            prep.load_protocol(self.protocol, True)

    def test_colliding_reference_sets_fail_without_resampling(self):
        files = fixture_files()
        for i in range(38, 60):
            del files['toothbrush/train/good/%03d.png' % i]
        protocol = fixture_protocol()
        protocol['expected_counts']['toothbrush']['train_good'] = 38
        # All eight remaining fit images must be selected at K8 for all seeds.
        with self.assertRaisesRegex(prep.AuditError, 'K8 reference seed sets collide'):
            self.run_fixture(files, protocol=protocol)
        self.failed_receipt('no resampling permitted')


if __name__ == '__main__':
    unittest.main()
