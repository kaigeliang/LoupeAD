"""Recreate ignored compact inputs from pinned repository evidence, without inference."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parent
p=json.loads((ROOT/'protocol.json').read_text());old=ROOT.parent/'p3_crop_boundary_v1/evidence/crop6_v1';halo=ROOT.parent/'hifusion_context_halo_v1';sub=ROOT.parent/'subspacead_matched_v1/completed'
pairs=[(old/'evaluation/index.json',ROOT/'inputs/labels.json')]
for c in p['classes']:
 for f in ['index.json','scores.json']:pairs.append((halo/c/f,ROOT/'inputs'/c/('halo_'+f)))
 for seed in p['seeds']:
  for f in ['scores.json','parameters.json','native_top.npy']:pairs.append((old/'groups'/f'{c}_s{seed}'/f,ROOT/'inputs'/c/f'baseline_{seed}_{f}'))
  pairs.append((sub/f'seed_{seed}'/c/'scores.csv',ROOT/'inputs'/c/f'subspace_{seed}_clean.csv'))
for source,dest in pairs:
 expected=p['inputs'][str(dest.relative_to(ROOT))]
 assert hashlib.sha256(source.read_bytes()).hexdigest()==expected,source
 if dest.exists():assert hashlib.sha256(dest.read_bytes()).hexdigest()==expected,dest
 else:dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
print('INPUTS_VERIFIED',len(pairs))
