"""Retirement gates on disposable fixture trees, never real server data."""
import importlib.util,json,os,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
TOOL=Path(os.environ.get('STORAGE_RETAIN_TOOL',Path(__file__).resolve().parents[1]/'scripts/maintenance/retain_server_artifacts.py'))
spec=importlib.util.spec_from_file_location('retention',TOOL);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

class RetirementTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name).resolve();self.source=self.root/'server';self.archive=self.root/'mac';self.source.mkdir();self.archive.mkdir()
  for name in ('old/predictions/empty','old_ctx/features','current','old/metrics','old_ctx/logs'):(self.source/name).mkdir(parents=True)
  (self.source/'old/predictions/a.bin').write_bytes(b'AAAA');(self.source/'old_ctx/features/b.bin').write_bytes(b'BBBB')
  (self.source/'current/keep.txt').write_text('protected');(self.source/'old/metrics/result.json').write_text('{}');(self.source/'old_ctx/logs/run.log').write_text('keep')
  self.p=self.root/'policy.json';r.save(self.p,dict(source_root=str(self.source),archive_root=str(self.archive),selected_directories=['old/predictions','old_ctx/features'],protected_directories=['current'],hash_workers=1,minimum_local_free_after_archive_bytes=1))
  self.m=self.root/'manifest.json';r.inventory(self.p,self.m)
  (self.archive/'payload/old').mkdir(parents=True);(self.archive/'payload/old_ctx').mkdir()
  shutil.copytree(self.source/'old/predictions',self.archive/'payload/old/predictions');shutil.copytree(self.source/'old_ctx/features',self.archive/'payload/old_ctx/features')
  r.save(self.archive/'transfer_receipt.json',{'status':'TRANSFER_COMPLETE'})
  self.v=self.root/'verified.json';self.b=self.root/'review.json'
 def tearDown(self):self.temp.cleanup()
 def verification(self):
  r.verify(self.p,self.m,self.v);r.save(self.b,dict(status='PASS_STORAGE_RETENTION_SAFETY_REVIEW',policy_sha256=r.sha(self.p),manifest_sha256=r.sha(self.m),verification_sha256=r.sha(self.v),tool_sha256=r.sha(TOOL)))
 def retire(self):r.retire(self.p,self.m,self.v,self.b,self.root/'retirement')
 def test_success_keeps_all_unselected_siblings(self):
  self.verification();self.retire()
  self.assertFalse((self.source/'old/predictions').exists());self.assertTrue((self.source/'old/metrics/result.json').is_file());self.assertTrue((self.source/'old_ctx/logs/run.log').is_file());self.assertEqual((self.source/'current/keep.txt').read_text(),'protected');self.assertEqual((self.archive/'payload/old/predictions/a.bin').read_bytes(),b'AAAA')
 def test_missing_empty_directory_rejected(self):
  (self.archive/'payload/old/predictions/empty').rmdir()
  with self.assertRaises(ValueError):r.verify(self.p,self.m,self.v)
 def test_extra_empty_directory_rejected(self):
  (self.archive/'payload/old/predictions/new').mkdir()
  with self.assertRaises(ValueError):r.verify(self.p,self.m,self.v)
 def test_local_corruption_stops_before_server_mutation(self):
  (self.archive/'payload/old/predictions/a.bin').write_bytes(b'ZZZZ')
  with self.assertRaises(RuntimeError):r.verify(self.p,self.m,self.v)
  self.assertTrue((self.source/'old/predictions/a.bin').exists())
 def test_actual_space_reserve_gate(self):
  with patch.object(r.shutil,'disk_usage',return_value=type('Disk',(),{'free':0})()):
   with self.assertRaises(RuntimeError):r.verify(self.p,self.m,self.v)
 def test_remote_new_file_stops_before_any_unlink(self):
  self.verification();(self.source/'old_ctx/features/new').write_text('new')
  with self.assertRaises(RuntimeError):self.retire()
  self.assertTrue((self.source/'old/predictions/a.bin').exists())
 def test_last_moment_same_size_restored_mtime_mutation_is_rejected(self):
  self.verification();original=r.tree;target=self.source/'old/predictions/a.bin'
  def mutate_after_full_validation(policy):
   result=original(policy);s=target.stat();target.write_bytes(b'ZZZZ');os.utime(target,ns=(s.st_atime_ns,s.st_mtime_ns));return result
  with patch.object(r,'tree',side_effect=mutate_after_full_validation):
   with self.assertRaises(RuntimeError):self.retire()
  self.assertTrue(target.exists())
 def test_missing_independent_gate_rejected(self):
  self.verification();b=r.read(self.b);b['manifest_sha256']='0'*64;self.b.write_text(json.dumps(b))
  with self.assertRaises(ValueError):self.retire()
  self.assertTrue((self.source/'old/predictions/a.bin').exists())
 def test_shared_inodes_are_retired_without_false_linkcount_failure(self):
  q=self.source/'old_ctx/features/link.bin';os.link(self.source/'old/predictions/a.bin',q);os.link(self.archive/'payload/old/predictions/a.bin',self.archive/'payload/old_ctx/features/link.bin')
  self.m.unlink();r.inventory(self.p,self.m);self.verification();self.retire();self.assertEqual((self.archive/'payload/old_ctx/features/link.bin').read_bytes(),b'AAAA')
 def test_protected_and_symlink_scopes_rejected(self):
  p=r.read(self.p);p['selected_directories']=['current']
  with self.assertRaises(ValueError):r.policy_check(p)
  (self.source/'link').symlink_to(self.source/'old/predictions',target_is_directory=True);p['selected_directories']=['link']
  with self.assertRaises(ValueError):r.policy_check(p)

 def dependency_policy(self,alias_into_selected=False):
  base=self.root/'dependency';meta=base/'research/outputs/deep_position_control_v1';meta.mkdir(parents=True);contractdir=base/'research/outputs/context_mixture_pilot_v1';contractdir.mkdir(parents=True)
  old=self.source/'current';features=old/'features';features.mkdir();saved=old/'preserved';saved.mkdir();rows=[]
  for i in range(587):
   q=features/(str(i)+'.bin')
   if i==0:
    target=self.source/'old/predictions/a.bin' if alias_into_selected else saved/'canonical.bin'
    if not alias_into_selected:target.write_bytes(b'A')
    q.symlink_to(target)
   else:q.write_bytes(b'A')
   rows.append({'path':str(q),'sha256':r.sha(q)})
  r.save(old/'scores.json',[]);r.save(old/'thresholds.json',{})
  r.save(old/'score_seal.json',{'files':{n:r.sha(old/n) for n in ('scores.json','thresholds.json')}})
  r.save(meta/'cache_inventory.json',{'entries':rows});r.save(contractdir/'contract.json',{'baseline_receipts':{'score_seal.json':r.sha(old/'score_seal.json')}})
  p=r.read(self.p);p.update(dependency_root=str(base),dependency_inventory_sha256=r.sha(meta/'cache_inventory.json'),dependency_contract_sha256=r.sha(contractdir/'contract.json'));return p
 def test_protected_alias_and_resolved_target_are_both_pinned(self):
  p=self.dependency_policy();closed=r.closure(p);self.assertIn(str(self.source/'current/features/0.bin'),closed);self.assertIn(str(self.source/'current/preserved/canonical.bin'),closed)
 def test_protected_alias_resolving_into_retirement_stops(self):
  with self.assertRaises(ValueError):r.closure(self.dependency_policy(True))
 def test_transfer_resumes_partial_without_deleting_source(self):
  p=r.read(self.p);p.update(host='fixture',transfer_workers=1,estimated_transfer_bytes=8);self.p.write_text(json.dumps(p));(self.archive/'transfer_receipt.json').unlink();(self.archive/'payload/old/predictions/a.bin').write_bytes(b'A')
  jobs=['old/predictions','old_ctx/features'];calls=[]
  def fake_rsync(cmd,**kwargs):
   self.assertEqual(cmd[0],'rsync');self.assertIn('--partial',cmd);source=Path(cmd[-2].split(':',1)[1]);dest=Path(cmd[-1]);shutil.copytree(source,dest,dirs_exist_ok=True);calls.append(cmd);return type('Result',(),{'returncode':0})()
  with patch.object(r.subprocess,'check_output',return_value=json.dumps(jobs)),patch.object(r.subprocess,'run',side_effect=fake_rsync):
   r.transfer(self.p);r.transfer(self.p)
  self.assertEqual(len(calls),2);self.assertEqual((self.archive/'payload/old/predictions/a.bin').read_bytes(),b'AAAA');self.assertTrue((self.source/'old/predictions/a.bin').exists());self.assertEqual(r.read(self.archive/'transfer_receipt.json')['status'],'TRANSFER_COMPLETE')

if __name__=='__main__':unittest.main()
