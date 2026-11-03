"""Audit pinned public I-BADAS metadata and replay author RGB decisions (CPU only)."""
import argparse, collections, csv, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image

def main(root, out):
    manifest = json.loads((root / 'manifest.json').read_text())
    for f in manifest['files']:
        assert hashlib.sha256((root / f['path']).read_bytes()).hexdigest() == f['sha256']
    lookup, scenes, train = {}, [], []
    for p in sorted(root.glob('test/*/annotations.coco.json')):
        x = json.loads(p.read_text())
        cats = {c['id']: c['name'] for c in x['categories']}
        tags = collections.defaultdict(set)
        for a in x['annotations']:
            tags[a['image_id']].add(cats[a['category_id']])
        counts = collections.Counter()
        for im in x['images']:
            k = p.parent.name + '/' + im['file_name']
            assert k not in lookup
            t = tags[im['id']]
            lookup[k] = dict(label=im['classification'], tags=sorted(t))
            counts[im['classification']] += 1
            counts['residual_and_nuisance'] += 'residual_content' in t and any(c.startswith('nuisance_') for c in t)
        scenes.append(dict(scene=p.parent.name, n=len(x['images']), counts=dict(counts)))
    for p in sorted(root.glob('train/real/*/*/annotations.coco.json')):
        x = json.loads(p.read_text())
        train.append(dict(scene=p.parent.parent.name, task=p.parent.name, n=len(x['images']), labels=dict(collections.Counter(im.get('classification', 'UNSPECIFIED') for im in x['images']))))
    masks = []
    for p in sorted(root.glob('test/*/anomaly/mask_residual/*.png')):
        q = p.parent.parent / 'mask_nuisance' / p.name
        a, b = np.asarray(Image.open(p)) > 0, np.asarray(Image.open(q)) > 0
        assert a.shape == b.shape and a.ndim == 2
        masks.append(dict(scene=p.parents[2].name, image=p.name, shape=list(a.shape), residual_pixels=int(a.sum()), nuisance_pixels=int(b.sum()), overlap_pixels=int((a & b).sum())))
    pred = list(csv.DictReader((root / 'scripts/conf_matrix/per_image_three_class_predictions_best_validation.csv').open()))
    groups = collections.defaultdict(list)
    for r in pred:
        groups[r['family'], r['model'], r['variant']].append(r)
    summaries, excluded = [], []
    rgb_keys = None
    for (family, model, variant), rr in sorted(groups.items()):
        if family != 'RGB':
            excluded.append(dict(family=family, model=model, variant=variant, n=len(rr), missing_task2_scores=sum(not r['task2_score'] for r in rr), reason='Different processed image identities not matched to raw COCO; incomplete stage2 for bypass. No multimodal comparison.'))
            continue
        counts = collections.Counter()
        confusion = collections.Counter()
        keys = set()
        for r in rr:
            parts = r['image_key'].split('/')
            key = parts[0][:6] + '/' + '/'.join(parts[1:])
            assert key not in keys
            keys.add(key)
            gt = {'empty_clean': 'good', 'empty_dirty': 'nuisance', 'non_empty': 'residual'}[lookup[key]['label']]
            assert gt == r['ground_truth_class']
            a = float(r['task1_score']) >= float(r['task1_threshold'])
            b = float(r['task2_score']) >= float(r['task2_threshold'])
            assert int(a) == int(r['task1_forwarded'])
            prediction = 'good' if not a else 'residual' if b else 'nuisance'
            assert prediction == r['predicted_class']
            confusion[gt + '_to_' + prediction] += 1
            counts[gt] += 1
            if gt == 'residual':
                counts['residual_tp_cascade'] += a and b
                counts['residual_tp_bypass'] += b
            else:
                counts['residual_fp_cascade'] += a and b
                counts['residual_fp_bypass'] += b
        if rgb_keys is None:
            rgb_keys = keys
        else:
            assert rgb_keys == keys
        summaries.append(dict(model=model, variant=variant, n=len(rr), counts=dict(counts), confusion=dict(confusion)))
    split_keys = {}
    for p in root.glob('exported_splits/*/*.csv'):
        rr = list(csv.DictReader(p.open()))
        keys = {r['image_path'].split('/test/')[-1] for r in rr}
        assert len(keys) == len(rr) and keys <= lookup.keys()
        split_keys[p.parent.name + '/' + p.name] = keys
    val = set().union(*(v for k, v in split_keys.items() if 'val_split' in k))
    test = set().union(*(v for k, v in split_keys.items() if 'test_split' in k))
    assert not val & test
    result = dict(status='PUBLIC_METADATA_AND_AUTHOR_RGB_REPLAY_VERIFIED_NOT_METHOD_GO', source=manifest,
                  scenes=scenes, train=train, mask_spotcheck=masks, rgb_results=summaries, excluded=excluded,
                  split_audit=dict(exported_test=len(test), exported_val=len(val), overlap=0, rgb_pred_unique=len(rgb_keys),
                                   rgb_pred_overlap_exported_val=len(rgb_keys & val), rgb_pred_not_in_exported_test=len(rgb_keys-test)),
                  preprocessing_audit={'initial_strict_comparison_mismatches':9,'resolved':'All 13872 RGB rows reproduce using inclusive >= at both stages; author convention, not a changed project threshold.', 'initial_multimodal_parse_failure':'Blank stage2 score; preserved as ineligible for bypass, not filled with zero.'},
                  limits=['Author validation-selected runs and thresholds; K/support budget not established. Not course-compliant benchmark or our fresh inference.',
                          'Annotation/path identity is not RGB content or physical-instance disjointness.',
                          'Six mask pairs are deterministic spotchecks, not full pixel QA.',
                          'Two tasks and nuisance separation are already dataset design; LAFT is direct methodological prior.',
                          'No model, no feature evidence, no proposed-method improvement, no causal proof.'],
                  new_forwards=0)
    with out.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(dict(test_images=len(lookup),train_rows=train,mask_spotcheck=masks,split=result['split_audit'])))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a = p.parse_args();main(a.root,a.out)
