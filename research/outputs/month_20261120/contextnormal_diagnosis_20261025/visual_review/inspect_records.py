import tarfile,gzip,json,csv,hashlib,collections,subprocess
from pathlib import Path
ROOT=Path('/Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap')
OUT=Path(__file__).parent
P=ROOT/'research/outputs/context_normal_v1/prediction'
with tarfile.open(P/'sealed_predictions.tar.gz') as t:
 with gzip.GzipFile(fileobj=t.extractfile('predictions/decisions.jsonl.gz')) as f: ds=[json.loads(l) for l in f]
 with gzip.GzipFile(fileobj=t.extractfile('predictions/matches.jsonl.gz')) as f: ms=[json.loads(l) for l in f]
with gzip.open(P/'results/paired_changes.csv.gz','rt') as f:
 labels={(r['image'],r['condition']):int(r['label']) for r in csv.DictReader(f)}
with tarfile.open(ROOT/'research/outputs/context_normal_v1/test_export/export_metadata.tar.gz') as t:
 raw=t.extractfile('bundle.json').read();assert hashlib.sha256(raw).hexdigest()=='84a945856408b2902c44410d82d0b6e7d7cd804f93bb4993bc1e7d7512d4a5b9'
 tb=json.loads(raw);tmap={(r['image_id'],r['condition']):r for r in tb['images']}
nbraw=(OUT/'normal_bundle.json').read_bytes();assert hashlib.sha256(nbraw).hexdigest()=='dede3ad78cd440ca2c28541bf039c842e173b3c9dc4b81212256c2946383a329'
nb=json.loads(nbraw);nmap={r['image_id']:r for r in nb['images'] if r['role']=='normal_fit'}
print('fit example',str(next(iter(nmap.values())))[:1800])
selected={}
for r in ds:
 key=(r['image_id'],r['condition'])
 if r['arm']=='ContextNormal' and r['G_HF'] and r['witness']['eligible'] and labels[key]==0:
  q=selected.setdefault(key,dict(image_id=key[0],condition=key[1],observations=[],cells=set()))
  q['observations'].append(dict(seed=r['seed'],HF_score=r['HF_score'],image_threshold=r['image_threshold'],pixel_threshold=r['pixel_threshold'],cells=r['witness']['cells'],witness_pixels=r['witness']['witness_pixels'],positive_pixels=r['witness']['positive_pixels']))
  q['cells'].update(tuple(x) for x in r['witness']['cells'])
assert len(selected)==25
ml={(r['image_id'],r['condition'],r['arm'],tuple(r['cell'])):r for r in ms}
inputs={};cases=[]
thresholds=json.loads((ROOT/'research/outputs/context_normal_v1/parallel_fit/completion_summary.json').read_text())['thresholds']['candle']
for i,(key,q) in enumerate(sorted(selected.items()),1):
 q['case_id']=f'C{i:02d}';q['cells']=sorted(q['cells']);q['matches']={arm:[ml[(*key,arm,c)] for c in q['cells']] for arm in ['ContextNormal','CenterNormal','ShuffledPair']};q['metadata']=tmap[key]; q['thresholds']=thresholds
 inputs[q['image_id']]=q['metadata']['source_image_file_sha256']
 for r in q['matches']['ContextNormal']+q['matches']['CenterNormal']:
  for d in r['donors']:inputs[d['image_id']]=nmap[d['image_id']]['source_image_file_sha256']
 cases.append(q)
(OUT/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
(OUT/'input_hashes.json').write_text(json.dumps(inputs,indent=2)+'\n')
print('cases',[(q['case_id'],Path(q['image_id']).name,q['condition'],len(q['cells'])) for q in cases])
print('unique RGB',len(inputs),'query original images',len({q['image_id'] for q in cases}))
for x in inputs:assert x.startswith('candle/Data/Images/Normal/') and '..' not in x and '\n' not in x
rgb=OUT/'rgb';rgb.mkdir(exist_ok=True)
missing=[x for x in sorted(inputs) if not (rgb/x).exists()]
if missing:
 command="python3 -c 'import sys,tarfile,pathlib; roots=[pathlib.Path(\"/data/disk1/home/kgliang033/runs/context_normal_test_export_20261025_v1/inputs/assets/rgb\"),pathlib.Path(\"/data/disk1/home/kgliang033/projects/aiaa3201/data/visa_course/raw\")]; t=tarfile.open(fileobj=sys.stdout.buffer,mode=\"w|gz\"); [(t.add(next(root/name for root in roots if (root/name).is_file()),arcname=name,recursive=False)) for name in sys.stdin.read().splitlines()]; t.close()'"
 proc=subprocess.run(['ssh','-o','BatchMode=yes','kliang-server',command],input=('\n'.join(missing)+'\n').encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
 import io
 with tarfile.open(fileobj=io.BytesIO(proc.stdout),mode='r:gz') as t:
  for m in t.getmembers():
   assert m.isfile() and m.name in inputs
   target=rgb/m.name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(t.extractfile(m).read())
for x,h in inputs.items():assert hashlib.sha256((rgb/x).read_bytes()).hexdigest()==h,x
print('ALL_RGB_HASHES_PASS')
