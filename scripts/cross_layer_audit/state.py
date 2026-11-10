"""Crash-safe single-writer ledger for a future explicitly authorized extraction."""
import fcntl,hashlib,json,os,time
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def atomic_json(path,value):
 path=Path(path); tmp=path.with_name(path.name+'.tmp')
 with open(tmp,'x') as f:
  json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
 fd=os.open(path.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)

class Ledger:
 def __init__(self,root,identity,allowed,cap,*,resume=False,check=lambda:None,created_unix=None):
  self.root=Path(root);self.identity=identity;self.allowed=set(allowed);self.cap=int(cap)
  if self.cap<=0 or len(self.allowed)!=len(allowed):raise ValueError('Bad view list/cap')
  if resume:
   if not self.root.is_dir():raise FileNotFoundError(self.root)
  else:self.root.mkdir(parents=True,exist_ok=False)
  self.lock=(self.root/'run.lock').open('a+')
  try:fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:self.lock.close();raise RuntimeError('Run is already locked')
  try:
   p=self.root/'ledger.json'
   if resume:
    self.data=json.loads(p.read_text())
    if self.data['identity']!=identity or self.data['cap']!=self.cap or set(self.data['allowed'])!=self.allowed:raise ValueError('Resume identity differs')
   else:
    self.data={'identity':identity,'cap':self.cap,'allowed':sorted(self.allowed),'rows':[],'created_unix':time.time() if created_unix is None else float(created_unix)};atomic_json(p,self.data)
   self.verify(check=check)
  except BaseException:self.close();raise
 def close(self):
  if not self.lock.closed:fcntl.flock(self.lock,fcntl.LOCK_UN);self.lock.close()
 def __enter__(self):return self
 def __exit__(self,*args):self.close()
 def verify(self,*,hash_files=True,check=lambda:None):
  rows=self.data['rows'];keys=[r['key'] for r in rows]
  if len(keys)!=len(set(keys)) or not set(keys)<=self.allowed or len(rows)>self.cap:raise ValueError('Ledger identities/cap')
  if any(r['status']!='COMMITTED' for r in rows):raise RuntimeError('Incomplete forward requires manual reconciliation; no auto retry')
  expected={r['key']+'.npz' for r in rows};actual={p.name for p in self.root.glob('*.npz')}
  if actual!=expected or list(self.root.glob('*.tmp')) or list(self.root.glob('*.pending')):raise RuntimeError('Orphan/temporary output')
  if hash_files:
   for r in rows:
    check()
    if sha(self.root/(r['key']+'.npz'))!=r['sha256']:raise ValueError('Committed file hash mismatch')
 def begin(self,key):
  self.verify(hash_files=False)
  if key not in self.allowed or any(r['key']==key for r in self.data['rows']):raise ValueError('Unknown or duplicate view')
  if len(self.data['rows'])>=self.cap:raise RuntimeError('Forward budget exhausted')
  self.data['rows'].append({'key':key,'status':'STARTED'});atomic_json(self.root/'ledger.json',self.data)
 def commit(self,key,source,metadata=None):
  rows=self.data['rows'];source=Path(source);target=self.root/(key+'.npz')
  if not rows or rows[-1]!={'key':key,'status':'STARTED'}:raise ValueError('No matching STARTED')
  if source.parent!=self.root or source.name!=key+'.pending' or target.exists():raise ValueError('Unsafe feature output')
  with source.open('rb') as f:os.fsync(f.fileno())
  digest=sha(source);os.rename(source,target)
  fd=os.open(self.root,os.O_RDONLY)
  try:os.fsync(fd)
  finally:os.close(fd)
  rows[-1]={'key':key,'status':'COMMITTED','sha256':digest,'metadata':metadata or {}};atomic_json(self.root/'ledger.json',self.data)
  return digest
