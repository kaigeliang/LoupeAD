#!/usr/bin/env python3
"""Join frozen six-class summaries without reweighting seed or class."""
import hashlib,json,pathlib,statistics
R=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
a=json.loads((R/'results.json').read_text());b=json.loads((R/'original_results.json').read_text());cells=a['cells']+[z for z in b['cells'] if z['condition']=='clean'];assert len(cells)==36 and len({(z['class'],z['seed']) for z in cells})==36
summary={}
for arm in ('Whole','HiFusion','candidate'):
 summary[arm]={'image':{mode:{k:statistics.mean(z['arms'][arm][mode][k] for z in cells) for k in ('auroc','ap','fpr','recall')} for mode in ('normal_cal','fixed_test_5fp')},'pixel':{k:statistics.mean(z['arms'][arm]['pixel'][k] for z in cells) for k in ('pixel_ap','pixel_auroc','aupro_005','aupro_030')}}
conditions={c:b['summary'][c] for c in ('clean','dim_070','bright_130','shift_12_m8')};transitions={k:sum(z['transitions_vs_HiFusion'][k] for z in cells) for k in ('gained_tp','lost_tp','new_fp','removed_fp')}
out={'scope':'VisA12 clean macro, three seeds, same 2162 exposed test images; original-six four-condition post-hoc expansion is not confirmation','n_classes':12,'n_seed_cells':len(cells),'summary':summary,'original_six_by_condition':conditions,'clean_transitions':transitions,'source_sha256':{'added_six_results':sha(R/'results.json'),'original_six_results':sha(R/'original_results.json')}};(R/'full12_summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summary,indent=2))
