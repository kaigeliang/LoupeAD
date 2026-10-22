"""Reuse sealed D043 same-condition system controls; no new inference."""
import sys,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import read,save,sha
from scripts.course.run_p3_rhpm import OUT
OLD=ROOT/'research/outputs/course_p3_af_v1'
def main():
 seals=read(OLD/'artifact_manifest.json')['sha256'];rows=[]
 for name in ['per_class.csv','ad_b2_control.csv']:
  assert sha(OLD/name)==seals[name]
  with (OLD/name).open() as f:
   rows.extend(r for r in csv.DictReader(f) if r['arm'] in ['Amulti','E_mean','AD_B2'])
 assert len(rows)==216
 with (OUT/'system_controls.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 save(OUT/'system_controls_receipt.json',dict(status='VERIFIED_REUSE',rows=len(rows),source_hashes={n:seals[n] for n in ['per_class.csv','ad_b2_control.csv']},pixel_threshold='same50 clean normal map-max rank49 in D043; preserved unchanged',no_new_forward=True))
if __name__=='__main__':main()
