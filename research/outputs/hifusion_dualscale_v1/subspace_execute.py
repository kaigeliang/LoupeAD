"""Operational correction of frozen SubspaceAD budget; no scoring changes."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((ROOT/'subspace_execution_plan.json').read_text())
assert sha(ROOT/'protocol.json')==plan['original_protocol_sha256']
assert sha(ROOT/'subspace_extension.py')==plan['original_extension_sha256']
assert sha(Path(__file__))==plan['wrapper_sha256']
pca=Path.home()/'runs/subspacead_comparison_20261114/code/src/subspacead/core/pca.py'
assert sha(pca)==plan['pca_source_sha256']
s=(ROOT/'subspace_extension.py').read_text()
for old,new,count in [('126','250',2),('3132','4248',2),('380','512',1),('3300','4300',1)]:
 assert s.count(old)==count,(old,s.count(old))
 s=s.replace(old,new)
namespace={'__file__':str(ROOT/'subspace_extension.py'),'__name__':'budget_corrected_extension'}
exec(compile(s,'<frozen-extension-budget-correction>','exec'),namespace)
namespace['main']()
r=ROOT/'subspace/controller_receipt.json';receipt=json.loads(r.read_text());receipt['execution_plan_sha256']=sha(ROOT/'subspace_execution_plan.json');r.write_text(json.dumps(receipt,indent=2)+'\n')
