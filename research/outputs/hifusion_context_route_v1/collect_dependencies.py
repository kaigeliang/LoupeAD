"""Capture and verify the existing server inputs before freezing a new run."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent;SOURCE=Path.home()/'runs/hifusion_context_halo_20261115/source'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
m=json.loads((ROOT/'inputs/manifest.json').read_text());sm=json.loads((Path.home()/'runs/subspacead_comparison_20261114/manifest.json').read_text());expected={r['image']:r['image_audit']['sha256'] for r in sm['samples']};images=set()
for c in ['capsules','chewinggum','candle']:
 s=m['classes'][c]
 for key in ['normal_fit','normal_threshold','test']:images.update(s[key])
 for seed in ['17','29','43']:
  assert s['references'][seed]==sm['classes'][c]['references'][seed]['4'];images.update(s['references'][seed])
files=[SOURCE/'pilot_core.py',SOURCE/'geometry.py',SOURCE/'assets/third_party/AnomalyDINO/src/backbones.py',SOURCE/'assets/weights/dinov2_vits14_pretrain.pth']+sorted((SOURCE/'assets/third_party/dinov2').rglob('*.py'))
pins={str(f.relative_to(SOURCE)):sha(f) for f in files}
assert pins['assets/weights/dinov2_vits14_pretrain.pth']=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
for im in sorted(images):
 h=sha(SOURCE/'assets/rgb'/im);assert h==expected[im],im;pins['assets/rgb/'+im]=h
(ROOT/'dependencies.json').write_text(json.dumps({'source':'~/runs/hifusion_context_halo_20261115/source','files':pins,'unique_rgb':len(images)},indent=2)+'\n');print('DEPENDENCIES_VERIFIED',len(images),flush=True)
