#!/usr/bin/env python3
"""Archive selected immutable trees; retire server copies only after strict gates.

Uses only bytes/stat/hash operations. Never loads images, models or GPU libraries.
Transfer is deliberately separate from retirement; interruption cannot auto-delete.
"""
import argparse,concurrent.futures,hashlib,json,os,shlex,shutil,stat,subprocess,time
from pathlib import Path

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def safe(root,rel):
 root=Path(root).absolute();rel=Path(rel)
 if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe relative path')
 p=root/rel
 if p.resolve()!=p:raise ValueError('Symlink or noncanonical path: '+str(p))
 return p

def policy_check(p):
 selected=p['selected_directories'];root=Path(p['source_root']).absolute()
 if not selected or len(set(selected))!=len(selected):raise ValueError('Missing/duplicate scope')
 roots=[safe(root,r) for r in selected];protected=[safe(root,r) for r in p['protected_directories']]
 for a in roots:
  if a==root or not a.is_relative_to(root):raise ValueError('Source root escape')
  for b in protected:
   if a==b or a in b.parents or b in a.parents:raise ValueError('Protected overlap: '+str(a))
  for b in roots:
   if a!=b and (a in b.parents or b in a.parents):raise ValueError('Nested selection')
 return root

def state(path):
 s=Path(path).lstat()
 if not stat.S_ISREG(s.st_mode):raise ValueError('Not regular: '+str(path))
 return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,mode=stat.S_IMODE(s.st_mode),uid=s.st_uid,gid=s.st_gid,inode=s.st_ino,device=s.st_dev,nlink=s.st_nlink,allocated_bytes=s.st_blocks*512)

def tree(p,hashes=True):
 root=policy_check(p);files={};dirs=[]
 for selected in p['selected_directories']:
  top=safe(root,selected)
  if not top.is_dir():raise ValueError('Selected tree absent: '+selected)
  for current,children,names in os.walk(top,followlinks=False):
   current=Path(current);safe(root,current.relative_to(root));dirs.append(str(current.relative_to(root)))
   for child in children:
    q=current/child
    if q.is_symlink() or not q.is_dir():raise ValueError('Unsafe directory')
   for name in names:
    q=current/name;safe(root,q.relative_to(root));s=state(q)
    if s['uid']!=os.getuid():raise ValueError('Foreign owner')
    files[str(q.relative_to(root))]=s
 if hashes:
  def work(item):
   rel,old=item;q=root/rel;digest=sha(q)
   if state(q)!=old:raise RuntimeError('File changed during hash: '+rel)
   return rel,{**old,'sha256':digest}
  collected={}
  with concurrent.futures.ThreadPoolExecutor(max_workers=p.get('hash_workers',2)) as pool:
   for i,(rel,row) in enumerate(pool.map(work,sorted(files.items()))):
    collected[rel]=row
    if (i+1)%2000==0:print(json.dumps({'hashed_files':i+1}),flush=True)
  files=collected
 return dict(files=files,directories=sorted(dirs))

def closure(p):
 """Pin full AB016 baseline closure, not just its587 feature entries."""
 base=p.get('dependency_root')
 if not base:return {}
 base=Path(base);names={'research/outputs/deep_position_control_v1/cache_inventory.json':p['dependency_inventory_sha256'],'research/outputs/context_mixture_pilot_v1/contract.json':p['dependency_contract_sha256']}
 protected={}
 for rel,h in names.items():
  q=safe(base,rel)
  if sha(q)!=h:raise RuntimeError('Dependency metadata changed')
  protected[str(q)]=h
 inv=read(base/'research/outputs/deep_position_control_v1/cache_inventory.json');entries=inv['entries']
 if len(entries)!=587:raise ValueError('Dependency must cover587')
 parents={str(Path(e['path']).parent.parent) for e in entries}
 if len(parents)!=1:raise ValueError('Ambiguous parent baseline')
 old=Path(next(iter(parents)))
 for e in entries:protected[str(Path(e['path']))]=e['sha256']
 contract=read(base/'research/outputs/context_mixture_pilot_v1/contract.json')
 for rel,h in contract['baseline_receipts'].items():protected[str(safe(old,rel))]=h
 if sha(old/'score_seal.json')!=protected[str(old/'score_seal.json')]:raise ValueError('Baseline seal identity')
 for rel,h in read(old/'score_seal.json')['files'].items():
  q=str(safe(old,rel))
  if q in protected and protected[q]!=h:raise ValueError('Conflicting dependency digest')
  protected[q]=h
 for name in ('scores.json','thresholds.json'):
  if str(old/name) not in protected:raise ValueError('Unbound baseline '+name)
 selected=[safe(p['source_root'],r) for r in p['selected_directories']]
 for name,digest in list(protected.items()):
  q=Path(name);resolved=q.resolve(strict=True)
  if any(a==s or s in a.parents or a in s.parents for a in (q,resolved) for s in selected):raise ValueError('Protected logical/realpath overlap')
  if sha(q)!=digest:raise RuntimeError('Protected dependency changed: '+name)
  if str(resolved) in protected and protected[str(resolved)]!=digest:raise ValueError('Conflicting protected alias digest')
  protected[str(resolved)]=digest
 return protected

def inventory(policy,out):
 p=read(policy);start=time.monotonic();protected=closure(p);t=tree(p)
 save(out,dict(status='FROZEN_ARCHIVE_MANIFEST',policy_sha256=sha(policy),tool_sha256=sha(__file__),source_root=p['source_root'],selected_directories=p['selected_directories'],protected_dependencies_sha256=protected,**t,total_bytes=sum(r['size'] for r in t['files'].values()),file_count=len(t['files']),seconds=time.monotonic()-start))

def transfer(policy):
 import fcntl
 p=read(policy);archive=Path(p['archive_root']);archive.mkdir(exist_ok=True)
 if archive.is_symlink():raise ValueError('Archive root symlink')
 with (archive/'.transfer.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  return transfer_locked(policy,p,archive)

def transfer_locked(policy,p,archive):
 for name in ('payload','logs'):safe(archive,name).mkdir(exist_ok=True)
 protocol=archive/'protocol.json'
 if protocol.exists():
  if read(protocol)!=p:raise ValueError('Resume policy mismatch')
 else:save(protocol,p)
 prior=archive/'transfer_receipt.json'
 if prior.exists() and read(prior)['status']=='TRANSFER_COMPLETE':return
 copied=sum(q.stat().st_size for q in (archive/'payload').rglob('*') if q.is_file() and not q.is_symlink())
 needed=max(0,p['estimated_transfer_bytes']-copied)+p['minimum_local_free_after_archive_bytes']
 if shutil.disk_usage(archive).free<needed:raise RuntimeError('Local space reserve')
 ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','ControlMaster=no','-o','ControlPath=none']
 listing="import json;from pathlib import Path;p=json.loads("+repr(json.dumps(p))+");r=Path(p['source_root']);jobs=[]\nfor i,s in enumerate(p['selected_directories']):\n q=r/s\n if i==0:\n  assert all(x.is_dir() and not x.is_symlink() for x in q.iterdir());jobs.extend(str(x.relative_to(r)) for x in sorted(q.iterdir()))\n else:jobs.append(s)\nprint(json.dumps(jobs))"
 jobs=json.loads(subprocess.check_output(ssh+[p['host'],'python3 -c '+shlex.quote(listing)],text=True))
 path=archive/'transfer_jobs.json'
 if path.exists():
  if read(path)!=jobs:raise ValueError('Transfer job set changed')
 else:save(path,jobs)
 run_id=str(time.time_ns());save(archive/'logs'/('transport-'+run_id+'.json'),dict(tool_sha256=sha(__file__),policy_sha256=sha(policy),ssh=ssh,workers=p['transfer_workers']))
 def copy(job):
  dest=safe(archive/'payload',job);dest.mkdir(parents=True,exist_ok=True);key=hashlib.sha256(job.encode()).hexdigest()[:16];attempts=[]
  for status in (archive/'logs').glob(key+'*.json'):
   old=read(status)
   if old.get('job')==job and old.get('status')=='COPIED':return dict(job=job,status='COPIED',reused_receipt=status.name)
  for attempt in range(3):
   log=archive/'logs'/(key+'-'+run_id+f'-{attempt}.log');start=time.monotonic()
   with log.open('x') as f:r=subprocess.run(['rsync','-a','--partial','--no-owner','--no-group','-e',shlex.join(ssh),p['host']+':'+str(Path(p['source_root'])/job)+'/',str(dest)+'/'],stdout=f,stderr=subprocess.STDOUT)
   attempts.append(dict(attempt=attempt,returncode=r.returncode,seconds=time.monotonic()-start,log=log.name))
   if not r.returncode:break
  result=dict(job=job,attempts=attempts,status='COPIED' if not r.returncode else 'FAILED')
  save(archive/'logs'/(key+'-'+run_id+'.json'),result);print(json.dumps(result),flush=True);return result
 with concurrent.futures.ThreadPoolExecutor(max_workers=p['transfer_workers']) as pool:results=list(pool.map(copy,jobs))
 if prior.exists():prior.rename(archive/('transfer_receipt_failed-'+sha(prior)[:16]+'.json'))
 save(prior,dict(status='TRANSFER_COMPLETE' if all(r['status']=='COPIED' for r in results) else 'TRANSFER_FAILED_NO_DELETION',policy_sha256=sha(policy),results=results))
 if not all(r['status']=='COPIED' for r in results):raise RuntimeError('Incomplete transfer; server files retained')

def verify(policy,manifest,out):
 start=time.time();p=read(policy);m=read(manifest);archive=Path(p['archive_root']);root=archive/'payload'
 if sha(policy)!=m['policy_sha256'] or read(archive/'transfer_receipt.json')['status']!='TRANSFER_COMPLETE':raise ValueError('Unbound/incomplete transfer')
 actual=set();actual_dirs=set()
 for selected in m['selected_directories']:
  top=safe(root,selected)
  if not top.is_dir():raise ValueError('Archive selected root absent')
  for current,dirs,names in os.walk(top,followlinks=False):
   actual_dirs.add(str(Path(current).relative_to(root)))
   for name in dirs:
    if (Path(current)/name).is_symlink():raise ValueError('Archive symlink')
   actual.update(str((Path(current)/n).relative_to(root)) for n in names)
 if actual!=set(m['files']) or actual_dirs!=set(m['directories']):raise ValueError('Archive exact file/directory set differs')
 for i,(rel,row) in enumerate(m['files'].items()):
  q=safe(root,rel);s=state(q)
  if s['size']!=row['size'] or sha(q)!=row['sha256'] or state(q)!=s:raise RuntimeError('Archive mismatch or mutation: '+rel)
  if (i+1)%2000==0:print(json.dumps({'verified_local_files':i+1}),flush=True)
 if shutil.disk_usage(archive).free<p['minimum_local_free_after_archive_bytes']:raise RuntimeError('Local free-space reserve after verification')
 save(out,dict(status='LOCAL_ARCHIVE_EVERY_FILE_SHA256_VERIFIED',started_unix=start,finished_unix=time.time(),directory_set_sha256=hashlib.sha256(json.dumps(sorted(actual_dirs)).encode()).hexdigest(),directory_count=len(actual_dirs),free_after_bytes=shutil.disk_usage(archive).free,policy_sha256=sha(policy),manifest_sha256=sha(manifest),archive_root=str(archive),file_count=len(actual),total_bytes=m['total_bytes'],tool_sha256=sha(__file__)))

def retire(policy,manifest,verification,review,out):
 p=read(policy);m=read(manifest);v=read(verification);b=read(review)
 if m['policy_sha256']!=sha(policy) or v['status']!='LOCAL_ARCHIVE_EVERY_FILE_SHA256_VERIFIED' or v['manifest_sha256']!=sha(manifest) or v['policy_sha256']!=sha(policy) or v['archive_root']!=p['archive_root'] or v['file_count']!=m['file_count'] or v['total_bytes']!=m['total_bytes']:raise ValueError('Archive verification gate')
 expected=dict(policy_sha256=sha(policy),manifest_sha256=sha(manifest),verification_sha256=sha(verification),tool_sha256=sha(__file__))
 if b.get('status')!='PASS_STORAGE_RETENTION_SAFETY_REVIEW' or any(b.get(k)!=h for k,h in expected.items()):raise ValueError('Independent review gate')
 protected=closure(p)
 if protected!=m['protected_dependencies_sha256']:raise RuntimeError('Protected dependency closure changed')
 current=tree(p)
 if current['files']!=m['files'] or current['directories']!=m['directories']:raise RuntimeError('Remote tree/stat/hash changed; nothing retired')
 root=Path(p['source_root']);before=shutil.disk_usage(root).free;out=Path(out);out.mkdir(exist_ok=False);save(out/'gate.json',dict(status='ALL_GATES_PASS_BEFORE_FIRST_UNLINK',**expected,protected_files=len(protected)))
 # Do not recursively remove trees. Unknown/new files cause rmdir to fail and stay.
 count=0;unlinked_by_inode={}
 with (out/'removed_files.jsonl').open('x') as log:
  for rel,row in m['files'].items():
   q=safe(root,rel)
   expected_state={k:x for k,x in row.items() if k!='sha256'};inode=(row['device'],row['inode']);expected_state['nlink']-=unlinked_by_inode.get(inode,0)
   if state(q)!=expected_state or sha(q)!=row['sha256'] or state(q)!=expected_state:raise RuntimeError('File changed at unlink: '+rel)
   q.unlink();unlinked_by_inode[inode]=unlinked_by_inode.get(inode,0)+1;count+=1;log.write(json.dumps(dict(path=rel,sha256=row['sha256'],size=row['size']))+'\n');log.flush()
 for rel in sorted(m['directories'],key=lambda x:len(Path(x).parts),reverse=True):safe(root,rel).rmdir()
 if closure(p)!=protected:raise RuntimeError('Post-retirement protected closure failure')
 save(out/'receipt.json',dict(status='SERVER_COPIES_RETIRED_MAC_ARCHIVE_PRESERVED',**expected,retired_files=count,retired_bytes=m['total_bytes'],free_before_bytes=before,free_after_bytes=shutil.disk_usage(root).free,protected_files_verified=len(protected),restore_from=str(Path(p['archive_root'])/'payload'),restore_to=p['source_root'],GPU_calls=0))

if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('stage',choices=['inventory','transfer','verify','retire']);a.add_argument('--policy',required=True,type=Path);a.add_argument('--manifest',type=Path);a.add_argument('--verification',type=Path);a.add_argument('--review',type=Path);a.add_argument('--out',type=Path);x=a.parse_args()
 if x.stage=='inventory':inventory(x.policy,x.out)
 elif x.stage=='transfer':transfer(x.policy)
 elif x.stage=='verify':verify(x.policy,x.manifest,x.out)
 else:retire(x.policy,x.manifest,x.verification,x.review,x.out)
