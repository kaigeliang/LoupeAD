import os,json,hashlib,tarfile,platform,shutil,time
from pathlib import Path
roots=[Path('/mnt/data/kaigeliang/context_normal_full_preflight_20261025_v1'),Path('/data/disk1/home/kgliang033/runs/context_normal_full_preflight_20261025_v1')]
root=next(p for p in roots if (p/'code_package.tar').is_file());d=json.loads((root/'deployment.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unpack(archive,target,expected):
 assert sha(archive)==expected and not target.exists();target.mkdir(parents=True)
 with tarfile.open(archive) as t:
  mm=t.getmembers()
  assert all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in mm)
  t.extractall(target,members=mm)
unpack(root/'code_package.tar',root/'repo',d['code_package_sha256'])
for n,h in d['files'].items():assert sha(root/'repo'/n)==h,n
for n,h in d['driver_sha256'].items():assert sha(root/'repo/cpu_driver'/n)==h,n
normal=[]
if (root/'normal_parity.tar').exists():
 unpack(root/'normal_parity.tar',root/'inputs/normal_export',d['normal_input_archive_sha256'])
 inv=json.loads((root/'normal_inventory.json').read_text());assert sha(root/'normal_inventory.json')==d['normal_input_inventory_sha256']
 pins={n:v['sha256'] for n,v in inv['metadata'].items()};pins.update({r['H']['path']:r['H']['sha256'] for r in inv['parity_H']})
 for n,h in pins.items():assert sha(root/'inputs/normal_export'/n)==h,n
 normal=[{'path':n,'sha256':h} for n,h in pins.items()]
r={'status':'PASS_DEPLOYMENT_SHA','utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'host':platform.node(),'uid':os.getuid(),'code_files':len(d['files'])+len(d['driver_sha256']),'normal_copied_files':normal,'normal_copy_complete_fit_cache':False,'deployment_sha256':sha(root/'deployment.json'),'protocol_sha256':d['protocol_sha256'],'load':os.getloadavg(),'cpu_count':os.cpu_count(),'memory':{l.split(':')[0]:l.split(':')[1].strip() for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith(('MemTotal:','MemAvailable:'))},'disk':shutil.disk_usage(root)._asdict(),'encoder_started':False,'new_GPU_jobs':0}
with (root/'deployment_verified.json').open('x') as f:json.dump(r,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in r.items() if k not in ['normal_copied_files','memory']}))
