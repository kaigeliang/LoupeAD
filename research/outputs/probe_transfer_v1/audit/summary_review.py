"""Independent secondary checks of saved target ranges and class/direction aggregation."""
import argparse, json, hashlib, math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
r=json.loads((a.run/'results.json').read_text());pred=json.loads((a.run/'predictions.json').read_text())
checks=0; classes={}; directions={}; cells=[]
for cell in r['per_class_direction']:
 rows=[x for x in pred if x['class_name']==cell['class_name'] and x['train_operator']==cell['train_operator'] and x['arm']=='simple']
 y=[x['target'] for x in rows]; n=len(y); mean=sum(y)/n
 assert len({x['image'] for x in rows})==cell['n_screen_images'];checks+=1
 assert n==cell['n_screen_images']*8;checks+=1
 for actual,expected in zip(cell['target_range'],[min(y),max(y)]):assert abs(actual-expected)<1e-12;checks+=1
 assert abs(cell['target_std']-math.sqrt(sum((v-mean)**2 for v in y)/n))<1e-12;checks+=1
 delta=cell['mae']['simple']-cell['mae']['probe'];raw_delta=cell['raw_mae']['simple']-cell['raw_mae']['probe']
 item=dict(class_name=cell['class_name'],train_operator=cell['train_operator'],test_operator=cell['test_operator'],mae_delta_IQR_units=delta,raw_map_MAE_delta=raw_delta,relative_reduction=delta/cell['mae']['simple'],target_range=cell['target_range'],target_std=cell['target_std'])
 cells.append(item);classes.setdefault(cell['class_name'],[]).append(cell);directions.setdefault(cell['train_operator'],[]).append(cell)
def aggregate(group):
 simple=sum(x['mae']['simple'] for x in group)/len(group);probe=sum(x['mae']['probe'] for x in group)/len(group)
 return dict(simple_MAE=simple,probe_MAE=probe,delta_IQR_units=simple-probe,relative_reduction=(simple-probe)/simple)
dictout=dict(status='PASS_SAVED_SUMMARY_RECONSTRUCTION',checks=checks,per_class={k:aggregate(v) for k,v in classes.items()},per_train_operator={k:aggregate(v) for k,v in directions.items()},positive_cell_points=sum(x['mae_delta_IQR_units']>0 for x in cells),total_cells=len(cells),cells=cells,limitations=['Class/direction point estimates are descriptive, not new success/failure gates or independently confirmed findings.','Delta is normalized response-MAE in fit-clean-ROI-IQR units, not a detection percentage point change.','Relative reductions divide by the corresponding saved simple MAE; no confidence intervals for relative ratios are asserted.'],source_sha256={x:hashlib.sha256((a.run/x).read_bytes()).hexdigest() for x in ['results.json','predictions.json']},auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_encoder_forwards=0)
a.output.parent.mkdir(exist_ok=True,parents=True)
with a.output.open('x') as f:json.dump(dictout,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({k:dictout[k] for k in ['status','checks','per_class','per_train_operator','positive_cell_points','total_cells']},ensure_ascii=False,indent=2))
