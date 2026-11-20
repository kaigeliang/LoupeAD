"""Read-only post-hoc diagnosis of sealed ContextNormal v1; no model or rule changes."""
import tarfile,gzip,json,csv,collections,statistics,hashlib
from pathlib import Path
ROOT=Path('/Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap')
p=ROOT/'research/outputs/context_normal_v1/prediction'
s=json.loads((p/'completion_summary.json').read_text()); archive=p/'sealed_predictions.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==s['archive_sha256'][archive.name]
receipt=json.loads((p/'results/receipt.json').read_text())
for n,h in receipt['artifacts'].items(): assert hashlib.sha256((p/'results'/n).read_bytes()).hexdigest()==h
fit=ROOT/'research/outputs/context_normal_v1/parallel_fit/completion_summary.json'
th=json.loads(fit.read_text())['thresholds']
with gzip.open(p/'results/paired_changes.csv.gz','rt') as f:
 labels={(r['class_name'],r['image'],r['condition']):int(r['label']) for r in csv.DictReader(f)}
with tarfile.open(archive) as t:
 with gzip.GzipFile(fileobj=t.extractfile('predictions/decisions.jsonl.gz')) as f: ds=[json.loads(l) for l in f]
 with gzip.GzipFile(fileobj=t.extractfile('predictions/matches.jsonl.gz')) as f: ms=[json.loads(l) for l in f]
def ik(r): return r['class_name'],r['image_id'],r['condition']
lookup={(*ik(r),r['arm'],tuple(r['cell'])):r for r in ms}
counts=collections.defaultdict(collections.Counter); alarms=collections.defaultdict(collections.Counter)
fractions=collections.defaultdict(list); sizes=collections.defaultdict(list); unique=collections.defaultdict(set)
for r in ms:
 t=th[r['class_name']][r['arm']]
 c=r['arm']=='CenterNormal' or r['C']<=t['t_ctx']; z=r['R']<=t['t_ctr']
 assert r['supported']==(r['valid'] and c and z)
 group=r['arm']+'/'+('normal_image' if labels[ik(r)]==0 else 'anomalous_image')
 counts[group]['supported' if c and z else 'context_only_fail' if not c and z else 'center_only_fail' if c and not z else 'both_fail']+=1
for r in ds:
 if r['arm']=='HF' or not r['G_HF']: continue
 group=r['arm']+'/'+('FP' if labels[ik(r)]==0 else 'TP')
 w=r['witness']; alarms[group][w['reason']]+=1
 if not w['eligible']: continue
 unique[group].add(ik(r)); rs=[lookup[(*ik(r),r['arm'],tuple(c))] for c in w['cells']]
 t=th[r['class_name']][r['arm']]
 fractions[group].append(sum(x['supported'] for x in rs)/len(rs)); sizes[group].append(len(rs))
 alarms[group]['all_center_pass']+=all(x['R']<=t['t_ctr'] for x in rs)
 if r['arm']!='CenterNormal': alarms[group]['all_context_pass']+=all(x['C']<=t['t_ctx'] for x in rs)
 assert not all(x['supported'] for x in rs) and not r['V'] and r['G_new']==r['G_HF']
result=dict(status='POST_HOC_SEALED_RECORD_REPLAY_PASS',source_archive=str(archive),source_sha256=s['archive_sha256'][archive.name],fit_summary_sha256=hashlib.sha256(fit.read_bytes()).hexdigest(),decisions=len(ds),match_records=len(ms),match_stage_counts=dict(counts),alarm_stage_counts=dict(alarms),eligible_support_fractions={k:dict(observations=len(v),unique_image_conditions=len(unique[k]),median=statistics.median(v),minimum=min(v),maximum=max(v),required_cells_min=min(sizes[k]),required_cells_median=statistics.median(sizes[k]),required_cells_max=max(sizes[k])) for k,v in fractions.items()},limits=['Read-only post-hoc development diagnosis; not independent confirmation.','Image-level labels label token groups, not individual token defect status.','Observation counts repeat seeds and conditions; matched cells omit seed duplicates.','Replayed saved distances/thresholds/support/decisions, not raw feature extraction, exhaustive nearest neighbors, or visual correspondence correctness.','No parameter changes, new predictions, training, GPU jobs or automation.','Cannot separate wrong visual correspondence from inadequate representation using these records alone.'])
out=Path(__file__).with_name('diagnosis.json');out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(out);print(json.dumps(result['eligible_support_fractions']['ContextNormal/FP']))
