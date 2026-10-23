"""Export compact private evidence; keep large raw maps and image assets on TAI."""
import json,tarfile,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
e=json.loads((R/'evaluation/results/evaluation_receipt.json').read_text());assert e['status']=='COMPLETE_VERIFIED'
files=set(p for p in R.iterdir() if p.is_file() and p.suffix in ('.py','.json','.log'))
for sub in ('groups','resume_history','evaluation/results','plots'):
 for p in (R/sub).rglob('*'):
  if p.is_file() and (p.suffix in ('.py','.json','.csv','.png','.pdf','.log') or p.name=='native_top.npy'):files.add(p)
files.add(R/'evaluation/index.json');files.add(R/'assets/manifest.json')
files={p for p in files if p.name!='compact_export_manifest.json'}
inv={str(p.relative_to(R)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)}
meta=dict(status='COMPACT_PRIVATE_EXPORT',files=inv,raw_maps_retained_at=str(R/'groups'),omitted='Raw maps, image assets, model weights and GT masks remain on private TAI; no Git changes')
(R/'compact_export_manifest.json').write_text(json.dumps(meta,indent=2)+'\n');files.add(R/'compact_export_manifest.json')
with tarfile.open(R/'compact_results.tar.gz','w:gz') as t:
 for p in sorted(files):t.add(p,arcname=str(p.relative_to(R)),recursive=False)
print(json.dumps(dict(files=len(files),bytes=(R/'compact_results.tar.gz').stat().st_size,sha256=sha(R/'compact_results.tar.gz'))))
