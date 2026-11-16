"""Rebuild ignored immutable inputs from repository evidence before copying run."""
from pathlib import Path
import json,gzip,shutil,hashlib
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[2]
def write(path,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():assert path.read_bytes()==data,path
 else:path.write_bytes(data)
def main():
 full=REPO/'research/course/visa12_v1/manifest.json';m=json.loads(full.read_text());write(ROOT/'inputs/full_manifest.json',full.read_bytes())
 specs={c:dict(m['p3_normal_split'][c],test=d['test'],references={s:d['references'][s]['4'] for s in ('17','29','43')}) for c,d in m['classes'].items()}
 write(ROOT/'inputs/manifest.json',json.dumps({'classes':specs},indent=2).encode())
 for c in specs:
  for s in ('17','29','43'):
   src=REPO/f'research/outputs/subspacead_matched_v1/completed/seed_{s}/{c}/scores.csv';write(ROOT/'inputs'/c/f'subspace_{s}_clean.csv',src.read_bytes())
 old={}
 for cohort in ('original','added'):
  with gzip.open(REPO/f'research/outputs/p3_crop_boundary_v1/evidence/visa12_hifusion_v1/{cohort}/test_scores.json.gz') as f:old.update(json.load(f))
 write(ROOT/'inputs/old_hifusion.json',json.dumps(old).encode())
 for f,h in json.loads((ROOT/'protocol.json').read_text())['input_hashes'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
 print('INPUTS_MATCH_PROTOCOL')
if __name__=='__main__':main()
