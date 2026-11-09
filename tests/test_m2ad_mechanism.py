"""Small algebra and logical-cohort contract regressions; no model or real pixels."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/research'))
from pnq_m2ad_mechanism import paired_covariance,shuffled_groups,covariance_basis,validate_cohort

def test_paired_matches_all_45_differences_with_nonzero_mean():
 x=np.random.default_rng(42).normal(size=(3,10,5,6))+np.arange(3)[:,None,None,None]*9
 direct=np.mean([np.outer(v,v) for group in x for i in range(10) for j in range(i) for v in group[i]-group[j]],axis=0)
 np.testing.assert_allclose(paired_covariance(x),direct,atol=1e-12)

def test_shuffle_preserves_each_light_budget_and_breaks_groups():
 x=np.arange(100).reshape(10,10,1,1);offsets=[3,0,8,1,9,2,6,4,7,5];y=shuffled_groups(x,offsets)
 for j in range(10):assert sorted(y[:,j,0,0])==sorted(x[:,j,0,0])
 for i in range(10):assert len(set((y[i,:,0,0]//10).tolist()))==10
 with pytest.raises(AssertionError):shuffled_groups(x,[0]*10)

def test_rank_guard_rejects_no_nuisance():
 with pytest.raises(AssertionError):covariance_basis(paired_covariance(np.ones((2,10,4,6))),2)

def cohort():
 roles={'reference':[f'Motor/Good/r{i}' for i in range(4)],'fit':[f'Motor/Good/f{i}' for i in range(10)],'cal':[f'Motor/Good/c{i}' for i in range(8)],'query':[f'Motor/{k}/q{i}' for k in ('Good','NG') for i in range(8)]};rows=[]
 for role,groups in roles.items():
  for g in groups:
   for l in (['01'] if role=='reference' else [f'{i:02d}' for i in range(1,11)]):
    path=g+'/A000_I'+l+'.png';rows.append(dict(role=role,group=g,id=path,image=path,light=l,view='000',official_split='test' if role=='query' else 'train',label=int('/NG/' in g),image_sha256='a'*64,mask='mask' if '/NG/' in g else '',mask_sha256='b'*64))
 return dict(status='FROZEN_QUALIFIED_LOGICAL_COHORT',roles=roles,references=[r for r in rows if r['role']=='reference'],samples=[r for r in rows if r['role']!='reference'])

def test_cohort_contract_rejects_leak_missing_light_and_bad_label():
 c=cohort();validate_cohort(c)
 c['roles']['cal'][0]=c['roles']['fit'][0]
 with pytest.raises(AssertionError):validate_cohort(c)
 c=cohort();c['samples'].pop()
 with pytest.raises(AssertionError):validate_cohort(c)
 c=cohort();c['samples'][-1]['label']=0
 with pytest.raises(AssertionError):validate_cohort(c)

def test_bundle_rejects_changed_audit_before_writing(tmp_path):
 import json,hashlib
 from prepare_m2ad_mechanism import bundle
 audit=tmp_path/'audit';audit.mkdir();g=audit/'geometry.json';g.write_text('[]')
 digest=hashlib.sha256(g.read_bytes()).hexdigest()
 (audit/'data_audit.json').write_text(json.dumps(dict(errors=[],gate_for_independent_physical_mechanism='NOT_PASSED',metadata_sha256='meta',output_sha256={'geometry.json':digest})))
 roster=tmp_path/'roster.json';roster.write_text(json.dumps(dict(metadata_sha256='meta')))
 g.write_text('[{}]');out=tmp_path/'input'
 with pytest.raises(AssertionError,match='AUDIT_OUTPUT_HASH_MISMATCH'):bundle(roster,audit,tmp_path/'absent.zip',out,tmp_path/'cohort.json')
 assert not out.exists()
