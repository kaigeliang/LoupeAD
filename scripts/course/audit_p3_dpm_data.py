"""Seal actual synthetic inputs and disclose filtering; no model or GT evaluation."""
import sys,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import read,save,sha,key
from scripts.course.run_p3_dpm_data import OUT,WORK,check
def main():
    p=check();receipt=read(OUT/'data_receipt.json');assert receipt['status']=='COMPLETE'
    assert sha(OUT/'synthetic_manifest.json')==receipt['manifest_sha256']
    inventory=read(OUT/'feature_inventory.json');assert sha(OUT/'feature_inventory.json')==receipt['inventory_sha256']
    for name,h in inventory.items():assert sha(ROOT/name)==h,name
    rows=[];excluded=[];metadata={};coverage={}
    for cls,g in p['splits'].items():
        cr=[]
        for image in g['train']+g['holdout']:
            path=WORK/'synthetic'/cls/key(image)/'metadata.json';d=read(path)
            assert d['image']==image;metadata[str(path.relative_to(ROOT))]=sha(path)
            rows.extend(d['records']);excluded.extend(d['exclusions']);cr.extend(d['records'])
        coverage[cls]={}
        for heldout in [False,True]:
            rr=[r for r in cr if r['heldout']==heldout]
            coverage[cls]['holdout' if heldout else 'train']=dict(records=len(rr),sources=len({r['image'] for r in rr}),
                sources_by_transform={str(v):len({r['image'] for r in rr if r['value']==v}) for v in [.8,1.2]},
                by_family=dict(collections.Counter(r['family'] for r in rr)),by_bin=dict(collections.Counter(r['bin'] for r in rr)))
    manifest=read(OUT/'synthetic_manifest.json');assert rows==manifest['records'] and excluded==manifest['exclusions']
    save(OUT/'metadata_inventory.json',metadata)
    save(OUT/'synthetic_input_audit.json',dict(status='PASS',files=len(inventory),metadata_files=len(metadata),coverage=coverage,
        exclusions=dict(collections.Counter(r['excluded'] for r in excluded)),real_GT_decodes=0))
    print('PASS',len(inventory),'files',coverage,flush=True)
if __name__=='__main__':main()
