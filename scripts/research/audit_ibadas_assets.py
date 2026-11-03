"""Check pinned public file identities, task labels, and decoded geometry spotchecks."""
import argparse, collections, hashlib, json
from pathlib import Path

def main(root,out):
    inventory=json.loads((root/'rgb_tree_inventory.json').read_text())
    entries={a['path']:a for f in inventory['folders'] for a in f['entries']}
    by_hash=collections.defaultdict(list)
    for p,a in entries.items():
        by_hash[('lfs-sha256',a['lfs']['oid']) if 'lfs' in a else ('git-blob-sha1',a['oid'])].append(p)
    labels={};geometry={}
    for p in sorted(root.glob('test/*/annotations.coco.json')):
        x=json.loads(p.read_text())
        for im in x['images']:
            k='test/'+p.parent.name+'/'+im['file_name'];labels[k]=im['classification'];geometry[k]=[im['width'],im['height']]
    for p in sorted(root.glob('train/real/*/*/annotations.coco.json')):
        x=json.loads(p.read_text())
        for im in x['images']:
            k=str(p.parent.relative_to(root))+'/rgb/'+im['file_name'];labels[k]=im['classification'];geometry[k]=[im['width'],im['height']]
    assert set(entries)==set(labels)
    meta1=json.loads((root/'meta_task1.json').read_text());meta2=json.loads((root/'meta_task2.json').read_text())
    m1={r['img_path']:r for rr in meta1['test'].values() for r in rr};m2={r['img_path']:r for rr in meta2['test'].values() for r in rr}
    assert m1.keys()==m2.keys()=={p for p in labels if p.startswith('test/')}
    for p,r in m1.items():assert r['anomaly']==int(labels[p]!='empty_clean')
    for p,r in m2.items():assert r['anomaly']==int(labels[p]=='non_empty')
    duplicates=[]
    for (kind,h),paths in by_hash.items():
        if len(paths)>1:
            duplicates.append(dict(hash_kind=kind,digest=h,paths=paths,labels=[labels[p] for p in paths],conflicting_labels=len({labels[p] for p in paths})>1,cross_split=any(p.startswith('train/') for p in paths) and any(p.startswith('test/') for p in paths)))
    spot=json.loads((root/'train_condition_spotcheck.json').read_text());mismatches=[]
    for r in spot:
        assert hashlib.sha256((root/r['path']).read_bytes()).hexdigest()==r['sha256']==entries[r['path']]['lfs']['oid']
        if r['size']!=geometry[r['path']]:mismatches.append(dict(path=r['path'],decoded_size=r['size'],coco_size=geometry[r['path']]))
    dup=json.loads((root/'duplicate_content_check.json').read_text());files=dup['files'];assert len(files)==2
    assert (root/files[0]['path']).read_bytes()==(root/files[1]['path']).read_bytes()
    for f in files:assert hashlib.sha256((root/f['path']).read_bytes()).hexdigest()==f['sha256']==entries[f['path']]['lfs']['oid']
    comparisons=[]
    for p in dup['prediction_pairs']:
        a,b=p['rows'];same=all(a[k]==b[k] for k in ['task1_score','task2_score']);comparisons.append(dict(model=p['model'],variant=p['variant'],both_scores_equal=same))
    result=dict(status='ASSET_AUDIT_COMPLETE_WITH_ANNOTATION_CONFLICTS',revision=inventory['revision'],file_count=len(entries),unique_encoded_content=len(by_hash),duplicates=duplicates,task_label_changes=sum(m1[p]['anomaly']!=m2[p]['anomaly'] for p in m1),metadata_png_geometry_mismatches=mismatches,decoded_spotchecks=spot,verified_duplicate=dup,duplicate_score_comparisons=comparisons,
      sources={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'rgb_tree_inventory.json',root/'task_meta_manifest.json',root/'meta_task1.json',root/'meta_task2.json',root/'train_condition_spotcheck.json',root/'duplicate_content_check.json']},
      visual_review=dict(status='MODEL_VISUAL_ONLY',selection='Lexicographically first image per each of 12 training scene/task folders',finding='Inspected pairs vary in pose, apparent size and background as well as cleanliness. Not matched physical before/after captures.',sheet='train_condition_spotcheck.jpg'),
      decision=['Quarantine both paths of the conflicting content group before any new sampling. Do not relabel either by model judgment.','Original author-score analyses and thresholds remain unchanged; annotate the source limitation.','Use decoded PNG dimensions; do not trust the three observed erroneous training COCO width/height entries.','A future reference-composition probe needs clean-to-clean control and explicit capture-condition confounding; no pure nuisance causal claim.','No whole-dataset invalidity claim. No new inference.'],
      limits=['Repository content identities do not exclude re-encoding, near duplicates or shared physical instance.','Only 12 normal images and the duplicate pair decoded, not all2799 RGB.','Masked input/mask-generation provenance remains unverified; score divergence alone is not proof of label leakage.','Root/README/checkpoint listings did not reveal AnomalyDINO raw maps; repository-wide absence not proved.'])
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ['file_count','unique_encoded_content','duplicates','task_label_changes','metadata_png_geometry_mismatches','duplicate_score_comparisons']}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
