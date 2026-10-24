"""Normal ID/content provenance and deterministic cache availability; no model."""
import sys,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
from PIL import Image
from scipy.fft import dctn

def main(base,out):
    check();began=time.time();assert not out.exists();out.mkdir(parents=True)
    manifest=read(ROOT/'research/outputs/course_p1p2/manifest.json')
    budget=read(ROOT/'research/outputs/p3_direction_d041/normal_budget_plan.json')
    mat=read(base/'data/visa_course/materialization.json');expected={r['path']:r['sha256'] for r in mat['files']}
    records=[];counts=[];near=[];hash_owners={};phashes={}
    for cls,spec in manifest['classes'].items():
        selected=set(budget['classes'][cls]['additional_threshold_ids'])
        refs={i for seed in spec['references'].values() for ids in seed.values() for i in ids}
        protected=set(spec['calibration']+spec['validation']+spec['test'])|refs
        assert len(selected)==153 and not selected&protected and selected<=set(spec['train'])
        for image in sorted(selected|protected):
            path=base/'data/visa_course/raw'/image;h=sha(path);assert h==expected[image],image
            # Images only, no masks. Near-duplicate signal is an audit flag, not a selection filter.
            rgb=Image.open(path).convert('RGB');pixels=hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest()
            gray=np.asarray(rgb.convert('L').resize((32,32),Image.Resampling.LANCZOS),float)
            low=dctn(gray,type=2,norm='ortho')[:8,:8].ravel();bits=low>np.median(low[1:]);ph=int.from_bytes(np.packbits(bits).tobytes(),'big');phashes[image]=ph
            owners=hash_owners.setdefault((cls,pixels),[]);owners.append(image)
            feat=base/'runs/course_p1p2_v1/features/common448'/f'{key(image+"|0")}.npz'
            ac=base/'runs/course_p1p2_v1/predictions/ac_common448'/cls/f'{key(image)}.npz'
            records.append(dict(class_name=cls,image=image,selected=image in selected,protected=image in protected,sha256=h,decoded_sha256=pixels,phash=f'{ph:016x}',dino_cache=feat.exists(),ac_cache=ac.exists()))
        duplicates=[ids for (c,h),ids in hash_owners.items() if c==cls and len(ids)>1 and any(i in selected for i in ids)]
        assert not duplicates,('EXACT_CONTENT_OVERLAP',duplicates)
        for image in sorted(selected):
            peers=sorted((phashes[image]^phashes[j]).bit_count() for j in protected)
            close=[j for j in sorted(protected) if (phashes[image]^phashes[j]).bit_count()<=4]
            for other in close:near.append(dict(class_name=cls,image=image,other=other,hamming=(phashes[image]^phashes[other]).bit_count()))
        counts.append(dict(class_name=cls,new=153,protected=len(protected),exact_duplicates=0,near_pairs=sum(r['class_name']==cls for r in near)))
        print('content audit',cls,counts[-1],flush=True)
    table(out/'images.csv',records)
    if near:table(out/'near_pairs.csv',near)
    save(out/'receipt.json',dict(status='PASS_ID_AND_EXACT_CONTENT',counts=counts,images=len(records),selected=918,near_pairs=len(near),acquisition_groups='UNKNOWN; pHash is not source provenance or proof of independence',near_duplicate_policy='Report flags; do not change frozen IDs or claim iid',new_dino_cache=sum(r['selected'] and r['dino_cache'] for r in records),new_ac_cache=sum(r['selected'] and r['ac_cache'] for r in records),materialization_sha256=sha(base/'data/visa_course/materialization.json'),artifacts={p.name:sha(p) for p in out.iterdir()},elapsed_seconds=time.time()-began))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(**vars(p.parse_args()))
