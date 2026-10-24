"""Independent synthetic numeric and corruption checks, without real data/models."""
import copy
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
import review_results as review
from research.course.metrics import PixelHistogram


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def matrix_manifest():
    # Official counts are test metadata only; no test image or GT file is opened.
    counts = [(209, 20, 63), (224, 58, 92), (219, 23, 109), (280, 28, 89), (264, 21, 57),
              (391, 40, 70), (245, 32, 92), (220, 22, 93), (267, 26, 141), (320, 41, 119),
              (230, 33, 84), (60, 12, 30), (213, 60, 40), (247, 19, 60), (240, 32, 119)]
    samples = []
    for cls, (nt, ng, na) in zip(review.CLASSES, counts):
        for i in range(nt + ng + na):
            role = 'calibration' if i < 20 else 'validation' if i < 30 else 'train' if i < nt else 'test'
            anomalous = i >= nt + ng
            folder = 'test/defect' if anomalous else 'test/good' if role == 'test' else 'train/good'
            image = '%s/%s/%03d.png' % (cls, folder, i)
            samples.append(dict(image=image, class_name=cls, role=role, label=int(anomalous), mask=None,
                                sample_id=review.key(image)))
    return dict(classes={c: {} for c in review.CLASSES}, samples=samples, fixture_only=False, audit_status='PASS')


class FormulaTests(unittest.TestCase):
    def test_tied_rank_metrics_against_sklearn_and_exact_alarms(self):
        rng = np.random.default_rng(7)
        cases = [([0, 1, 0, 1], [1., 1., 1., 1.]),
                 ([0, 0, 1, 1], [19., 20., 19., 20.])]
        for size in (8, 31, 90):
            cases.append((np.arange(size) % 2, rng.integers(-2, 4, size=size).astype(float)))
        for labels, scores in cases:
            with self.subTest(size=len(labels), ties=len(set(scores))):
                got = review.independent_image_metrics(labels, scores, list(range(20)), list(range(20)))
                self.assertAlmostEqual(got['image_auroc'], roc_auc_score(labels, scores), places=14)
                self.assertAlmostEqual(got['image_ap'], average_precision_score(labels, scores), places=14)
                self.assertEqual(got['threshold'], 19)
        got = review.independent_image_metrics(*cases[1], list(range(20)), list(range(20)))
        self.assertEqual((got['false_positive_images'], got['true_positive_images'], got['false_negative_images']), (1, 1, 1))
        tied = review.independent_image_metrics([0, 1], [2, 2], [2]*20, [3]*20)
        self.assertEqual(tied['false_positive_images'], 0)
        self.assertEqual(tied['true_positive_images'], 0)
        for normals in (list(range(19)), [float('nan')]*20):
            with self.assertRaises(ValueError): review.independent_image_metrics([0, 1], [0, 1], normals, [0]*20)

    def test_exact_pixel_ties_vertical_segments_and_equal_region_weighting(self):
        gt = np.array([[1, 0], [0, 0]], bool)
        equal = review.exact_pixel_curve([np.zeros((2, 2))], [gt])
        for key, value in [('pixel_auroc', .5), ('pixel_ap', .25), ('aupro_005', .025), ('aupro_030', .15)]:
            self.assertAlmostEqual(equal[key], value, places=14)
        perfect = review.exact_pixel_curve([gt.astype(float)], [gt])
        self.assertTrue(all(abs(perfect[k]-1) < 1e-14 for k in review.PIXEL_METRICS))
        gt2 = np.zeros((3, 4), bool); gt2[0, :3] = True; gt2[2, 3] = True
        scores = np.zeros((3, 4)); scores[0, :3] = 1
        weighted = review.exact_pixel_curve([scores], [gt2])
        self.assertEqual(weighted['regions'], 2)
        self.assertAlmostEqual(weighted['aupro_005'], .5125, places=14)
        with self.assertRaisesRegex(ValueError, 'support'):
            review.exact_pixel_curve([np.zeros((2, 2))], [np.zeros((2, 2), bool)])

    def test_exact_full_identity_count_and_missing_role_rejection(self):
        m = matrix_manifest()
        ids = review.expected_layout(m)
        self.assertEqual(len(ids), 58725)
        self.assertEqual(sum(s['role'] == 'calibration' for _, s in ids.values()), 8700)
        self.assertEqual(sum(s['role'] == 'test' for _, s in ids.values()), 50025)
        m['samples'][0]['role'] = 'train'
        with self.assertRaisesRegex(ValueError, 'role counts'): review.expected_layout(m)

    def test_fixed_subset_selection_cannot_follow_score_or_input_order(self):
        m = matrix_manifest()
        expected = review.fixed_pixel_samples(m['samples'], 'toothbrush')
        altered = copy.deepcopy(m['samples'][::-1])
        for i, row in enumerate(altered): row['score'] = float(i)
        self.assertEqual([s['image'] for s in expected], [s['image'] for s in review.fixed_pixel_samples(altered, 'toothbrush')])
        self.assertEqual([s['label'] for s in expected], [0]*4+[1]*4)

    def test_full_macro_seed_and_csv_recomputation_with_wrong_std_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/review.OUT_REL; tables = out/'tables'; tables.mkdir(parents=True)
            metrics = {}
            for j, cid in enumerate(review.CONFIGS):
                metrics[cid] = {}
                for i, cls in enumerate(review.CLASSES):
                    value = (.2 + .2*((j-5) % 3) if cid.startswith('ad_') else .3) + i*.001
                    metrics[cid][cls] = dict({k: value for k in review.METRICS}, threshold=.1, map_threshold=.2,
                                            normal_images=4, anomaly_images=4, calibration_normals=20)
            summary = {cid: {k: float(np.mean([metrics[cid][c][k] for c in review.CLASSES]))
                             for k in review.METRICS} for cid in review.CONFIGS}
            save(out/'summary.json', {'mvtec_ad15': summary})
            rows = []
            for cid in review.CONFIGS:
                for cls in review.CLASSES:
                    v = metrics[cid][cls]
                    if cid.startswith('ad_'):
                        words = cid.split('_'); track = '_'.join(words[1:-2]); method = 'ad'; shot = words[-2][1:]; seed = words[-1][1:]
                    else:
                        method = 'template_noalign' if cid.startswith('template_noalign') else cid.split('_')[0]
                        track = cid[len(method)+1:]; shot = '4' if method.startswith('template') else '0'; seed = '17' if method in ('template', 'template_noalign', 'ae') else ''
                    rows.append(dict(configuration=cid, class_name=cls, method=method, track=track, shot=shot, seed=seed, **{k: v[k] for k in review.METRICS},
                                     image_threshold=v['threshold'], map_threshold=v['map_threshold'], normal_images=4,
                                     anomaly_images=4, calibration_normals=20))
            def csvwrite(path, entries):
                with path.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(entries[0])); writer.writeheader(); writer.writerows(entries)
            csvwrite(tables/'per_class_all_configurations.csv', rows)
            macro, seed_rows = [], []
            for cid in review.CONFIGS[:5]:
                method, track = cid.rsplit('_common', 1) if cid.endswith('_common448') else ('ac', None)
                track = 'common448' if track is not None else 'native_ac518'
                macro.append(dict(cohort='mvtec_ad15', method=method, track=track, shot='4' if method.startswith('template') else '0', reference_seed_runs=1,
                                  **{k+'_mean': summary[cid][k] for k in review.METRICS}, **{k+'_std': '' for k in review.METRICS}))
            for track in ('common448', 'native_ad448'):
                for shot in (1, 2, 4, 8):
                    cids = ['ad_%s_k%d_s%d' % (track, shot, s) for s in (17, 29, 43)]
                    for cls in [None]+list(review.CLASSES):
                        row = dict(cohort='mvtec_ad15', method='ad', track=track, shot=str(shot), reference_seed_runs=3)
                        for k in review.METRICS:
                            values = [metrics[cid][cls][k] if cls else summary[cid][k] for cid in cids]
                            row[k+'_mean'], row[k+'_std'] = float(np.mean(values)), float(np.std(values, ddof=1))
                        if cls: row['class_name'] = cls; seed_rows.append(row)
                        else: macro.append(row)
            csvwrite(tables/'macro_mean_std.csv', macro); csvwrite(tables/'ad_per_class_mean_std.csv', seed_rows)
            self.assertLessEqual(review.verify_aggregates(root, metrics), 1e-12)
            seed_rows[0]['image_auroc_std'] = 0.
            csvwrite(tables/'ad_per_class_mean_std.csv', seed_rows)
            with self.assertRaisesRegex(ValueError, 'ddof1'): review.verify_aggregates(root, metrics)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def group(self):
        cls, cid = 'toothbrush', 'template_common448'
        run, out = self.root/review.RUN_REL, self.root/review.OUT_REL
        ident = {'identity_sha256': 'synthetic-source-input-identity'}
        save(run/'run_identity.json', ident)
        freeze = dict(protocol_sha256='p', manifest_sha256='m', metadata_sha256={})
        evaluation = dict(source_sha256={'synthetic-code': 'sourcehash'})
        samples, inputs, predictions = [], [], []
        normals, maxima, testscores, labels = [], [], [], []
        lo, hi = float('inf'), -float('inf')
        for i in range(28):
            calibration, anomalous = i < 20, i >= 24
            role = 'calibration' if calibration else 'test'
            folder = 'train/good' if calibration else 'test/defect' if anomalous else 'test/good'
            image = cls+'/%s/%03d.png' % (folder, i)
            mask = cls+'/ground_truth/defect/%03d_mask.png' % i if anomalous else None
            score = i/1000 if calibration else [.018, .019, .02, .021, .018, .019, .9, .95][i-20]
            array = np.full((448, 448), score, np.float32)
            s = dict(image=image, role=role, class_name=cls, label=int(anomalous), mask=mask, sample_id=review.key(image))
            if mask:
                path = self.root/review.DATA_REL/mask; path.parent.mkdir(parents=True, exist_ok=True)
                gt = np.zeros((14, 14), np.uint8); gt[3:7, 4:8] = 255
                Image.fromarray(gt).save(path); s['mask_audit'] = {'sha256': review.sha(path)}
            samples.append(s)
            rel = 'predictions/%s/%s/%s.json' % (cid, cls, review.key(image))
            path = run/rel; path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path.with_suffix('.npz'), map=array)
            meta = dict(image=image, role=role, class_name=cls, configuration=cid, score=score,
                        protocol_sha256='p', manifest_sha256='m', identity_sha256=ident['identity_sha256'],
                        map_sha256=review.sha(path.with_suffix('.npz')))
            save(path, meta); freeze['metadata_sha256'][rel] = review.sha(path)
            inputs.append(dict(image=image, role=role, label=int(anomalous), mask=mask,
                               mask_sha256=(s.get('mask_audit') or {}).get('sha256'),
                               meta_sha256=review.sha(path), map_sha256=meta['map_sha256']))
            if calibration:
                normals.append(score); maxima.append(float(array.max()))
            else:
                labels.append(int(anomalous)); testscores.append(score)
                lo, hi = min(lo, float(array.min())), max(hi, float(array.max()))
        metric = dict(image_auroc=roc_auc_score(labels, testscores), image_ap=average_precision_score(labels, testscores),
                      threshold=.019, map_threshold=max(maxima), fpr=.5, recall=.5,
                      fpr_wilson95=[.15003898915214947, .8499610108478506], normal_images=4, anomaly_images=4,
                      false_positive_images=2, true_positive_images=2, false_negative_images=2,
                      calibration_normals=20, target_calibration_alpha=.05, metric_resolution=[448, 448],
                      histogram_bins=65536, score_bin_width=(hi-lo)/65535,
                      **{k: .5 for k in review.PIXEL_METRICS})
        samples.sort(key=lambda s: s['image'])
        ordered = [s for s in samples if s['role']=='calibration']+[s for s in samples if s['role']=='test']
        by_image = {r['image']: r for r in inputs}; inputs = [by_image[s['image']] for s in ordered]
        for s in ordered[20:]:
            meta = review.read(run/'predictions'/cid/cls/(review.key(s['image'])+'.json'))
            pred = int(meta['score'] > .019)
            result = ('TP' if pred else 'FN') if s['label'] else ('FP' if pred else 'TN')
            predictions.append(dict(configuration=cid, class_name=cls, image=s['image'], label=s['label'],
                                    score=meta['score'], threshold=.019, map_threshold=max(maxima),
                                    prediction=pred, result=result, mask=s['mask']))
        payload = dict(configuration=cid, protocol_sha256='p', manifest_sha256='m',
                       source_sha256=evaluation['source_sha256'], run_identity_sha256=review.sha(run/'run_identity.json'),
                       metric_environment={'synthetic': 'only'}, inputs=inputs)
        detail = dict(configuration=cid, class_name=cls, status='EVALUATED', protocol_sha256='p', manifest_sha256='m',
                      run_identity_sha256=review.sha(run/'run_identity.json'), source_sha256=evaluation['source_sha256'],
                      metric_environment={'synthetic': 'only'}, input_signature_sha256=review.digest(payload),
                      inputs=payload, metrics=metric, predictions=predictions)
        self.cid, self.cls = cid, cls
        self.detail_path = run/'metrics'/cid/(cls+'.json')
        self.compact_path = out/'metrics'/cid/(cls+'.json')
        save(self.detail_path, detail)
        compact = {k: v for k, v in detail.items() if k not in ('inputs', 'predictions')}
        compact.update(detail_path=self.detail_path.relative_to(self.root).as_posix(), detail_sha256=review.sha(self.detail_path))
        save(self.compact_path, compact)
        return cid, cls, samples, ident, freeze, evaluation, metric

    def rewrite_detail(self, detail):
        save(self.detail_path, detail)
        compact = review.read(self.compact_path)
        compact['detail_sha256'] = review.sha(self.detail_path)
        compact['input_signature_sha256'] = detail['input_signature_sha256']
        save(self.compact_path, compact)

    def test_group_stream_checks_fpfn_ties_mapmax_and_pixel_oracle(self):
        args = self.group()
        row, errors, selected, maps, bounds, nbytes, error = review.verified_group(self.root, *args)
        self.assertLessEqual(error, 1e-12)
        self.assertEqual((row['false_positive_images'], row['false_negative_images']), (2, 2))
        self.assertEqual(row['test_ties_at_threshold'], 2)
        self.assertEqual(row['calibration_ties_at_threshold'], 1)
        self.assertEqual(len(errors), 4); self.assertGreater(nbytes, 0)
        result = review.pixel_check(self.root, args[0], args[1], selected, maps, bounds, PixelHistogram)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['pixels'], 8*448*448)
        self.assertEqual(result['full_class_score_range'], list(bounds))

    def test_fixed_pixel_failure_retains_identity_without_replacement(self):
        args = self.group()
        _, _, selected, maps, bounds, _, _ = review.verified_group(self.root, *args)
        class WrongHistogram:
            def __init__(self, *args): pass
            def add(self, *args): pass
            def result(self): return {k: -1. for k in review.PIXEL_METRICS}
        result = review.pixel_check(self.root, args[0], args[1], selected, maps, bounds, WrongHistogram)
        self.assertEqual(result['status'], 'FAIL_REVIEW_PRECISION')
        self.assertEqual(result['images'], [s['image'] for s in selected])
        bad = copy.deepcopy(selected)
        target = next(s for s in bad if s['mask'])
        path = self.root/review.DATA_REL/target['mask']
        Image.fromarray(np.zeros((14,14), np.uint8)).save(path)
        target['mask_audit']['sha256'] = review.sha(path)
        with self.assertRaisesRegex(ValueError, 'nonempty binary'):
            review.pixel_check(self.root, args[0], args[1], bad, maps, bounds, PixelHistogram)

    def test_metadata_tamper_rejected_before_metrics(self):
        args = self.group()
        first = next(iter(args[4]['metadata_sha256']))
        path = self.root/review.RUN_REL/first
        value = review.read(path); value['score'] = 99; save(path, value)
        with self.assertRaisesRegex(ValueError, 'metadata differs'): review.verified_group(self.root, *args)

    def test_detail_signature_lineage_cannot_be_forged_by_rehashing_payload(self):
        args = self.group()
        detail = review.read(self.detail_path); detail['inputs']['protocol_sha256'] = 'wrong'
        detail['input_signature_sha256'] = review.digest(detail['inputs'])
        self.rewrite_detail(detail)
        with self.assertRaisesRegex(ValueError, 'input-signature lineage'): review.verified_group(self.root, *args)

    def test_fpfn_label_mismatch_rejected(self):
        args = self.group()
        detail = review.read(self.detail_path); detail['predictions'][0]['result'] = 'WRONG'
        self.rewrite_detail(detail)
        with self.assertRaisesRegex(ValueError, 'FP/FN decision'): review.verified_group(self.root, *args)

    def test_array_hash_shape_dtype_nonfinite_and_object_rejected(self):
        path = self.root/'array.npz'
        for array in (np.zeros((2, 2), np.float32), np.zeros((448, 448), np.float64),
                      np.full((448, 448), np.nan, np.float32), np.array([object()], dtype=object)):
            with self.subTest(dtype=str(array.dtype), shape=array.shape):
                np.savez_compressed(path, map=array)
                with self.assertRaises(ValueError): review.prediction_array(path, review.sha(path), 'template_common448')
        np.savez_compressed(path, map=np.zeros((448,448),np.float32))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'): review.prediction_array(path, '0'*64, 'template_common448')
        with self.assertRaisesRegex(ValueError, 'members'): review.prediction_array(path, review.sha(path), 'ad_common448_k4_s17')

    def test_failure_receipt_and_refusal_to_overwrite(self):
        out = self.root/'audit'
        with self.assertRaises(FileNotFoundError): review.audit(self.root, out)
        value = review.read(out/'review.json')
        self.assertEqual(value['status'], 'FAILED'); self.assertEqual(value['failure']['stage'], 'authenticate')
        before = (out/'review.json').read_bytes()
        with self.assertRaises(FileExistsError): review.audit(self.root, out)
        self.assertEqual((out/'review.json').read_bytes(), before)

    def test_plan_drift_fails_before_data_or_result_payload_access(self):
        plan = copy.deepcopy(review.PLAN); plan['pixel_classes'] = ['bottle', 'carpet', 'capsule']
        save(self.root/review.PROTOCOL_REL, {'result_audit_plan': plan})
        save(self.root/review.MANIFEST_REL, {})
        with self.assertRaisesRegex(ValueError, 'audit plan changed'): review.authenticate(self.root)


if __name__ == '__main__':
    unittest.main()
