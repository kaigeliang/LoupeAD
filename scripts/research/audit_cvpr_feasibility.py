#!/usr/bin/env python3
"""Read-only CPU audit of committed compact crop scores, independent brute force."""
import argparse, csv, gzip, hashlib, json, math, statistics, subprocess
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True,help='Repository root containing committed p3_crop_boundary_v1 evidence')
parser.add_argument('--output',type=Path,required=True,help='New JSON receipt path outside frozen evidence')
args=parser.parse_args()
ROOT = args.root.resolve()
P = ROOT / 'research/outputs/p3_crop_boundary_v1'
E = P / 'evidence'
S = E / 'crop6_v1'
F = E / 'crop6_fpr_analysis_v1'
hashes = {}
publication_manifest=json.loads((P/'publication_manifest.json').read_text())
publication = {r['path']: r['sha256'] for r in publication_manifest['files']}
assert not args.output.resolve().is_relative_to(P.resolve()), 'Do not overwrite frozen evidence'
assert not args.output.exists(), 'Output already exists; use a fresh receipt path'
def read(path, gz=False):
    b=path.read_bytes(); digest=hashlib.sha256(b).hexdigest()
    rel=str(path.relative_to(P)); hashes[rel]=digest
    assert publication[rel] == digest, rel
    return json.loads(gzip.decompress(b) if gz else b)
def rows(path):
    b=path.read_bytes(); rel=str(path.relative_to(P)); hashes[rel]=hashlib.sha256(b).hexdigest()
    assert publication[rel]==hashes[rel],rel
    return list(csv.DictReader(b.decode().splitlines()))
def counts(y,s,t):
    tp=sum(a==1 and v>t for a,v in zip(y,s)); fp=sum(a==0 and v>t for a,v in zip(y,s))
    return dict(tp=tp,fp=fp,recall=tp/sum(y),fpr=fp/(len(y)-sum(y)))
def auroc(y,s):
    pos=[v for a,v in zip(y,s) if a];neg=[v for a,v in zip(y,s) if not a]
    return sum((v>w)+0.5*(v==w) for v in pos for w in neg)/(len(pos)*len(neg))
def oracle(y,s,alpha):
    cap=math.floor(alpha*(len(y)-sum(y))+1e-10)
    options=[counts(y,s,t) for t in [-math.inf]+sorted(set(s))+[math.inf]]
    eligible=[r for r in options if r['fp']<=cap]
    return max(eligible,key=lambda r:(r['tp'],-r['fp']))
def key(g,m): return g['class_name'],int(g['seed']),g['condition'],m
native_csv={key(r,r['arm']):r for r in rows(S/'evaluation/results/image_metrics.csv')}
fixed_csv={key(r,r['method'])+(float(r['alpha']),):r for r in rows(F/'results/fixed_fpr_cells.csv')}
normal_csv={key(r,r['method'])+(float(r['alpha']),):r for r in rows(F/'results/normal_only_cells.csv')}
compact=read(S/'independent_image_audit_inputs.json.gz',True)
read(S/'protocol.json'); read(F/'analysis_plan.json')
groups=compact['groups']; methods=['AD_P','W_same_readout','HiFusion','LoFusion']
classes={'candle','capsules','cashew','chewinggum','fryum','pipe_fryum'}
conditions={'clean','dim_070','bright_130','shift_12_m8'}
expected_groups={(c,s,t) for c in classes for s in [17,29,43] for t in conditions}
actual_groups=[(g['class_name'],int(g['seed']),g['condition']) for g in groups]
assert len(actual_groups)==len(set(actual_groups))==72
assert set(actual_groups)==expected_groups
cal={};raw={}; groups_files=sorted((S/'groups').glob('*/scores.json'))
assert len(groups_files)==18
for file in groups_files:
    records=read(file); params=read(file.with_name('parameters.json')); receipt=read(file.with_name('score_receipt.json'))
    for name in ['scores.json','parameters.json']:
        assert receipt['artifacts'][name]==hashes[str(file.with_name(name).relative_to(P))]
    for r in records:
        if r['group']=='test':
            raw_key=(r['class_name'],r['seed'],r['condition'],r['image'])
            assert raw_key not in raw, raw_key
            raw[raw_key]=r['scores']
    for m in methods:
        vals=sorted(r['scores'][m] for r in records if r['group']=='normal_threshold')
        assert len(vals)==50 and vals[48]==params['arms'][m]['threshold']
        cal[(records[0]['class_name'],records[0]['seed'],m)]=vals
native=[];fixed=[];normal=[]; checks=0;maxerr=0.0; ids=set()
class_ids={}
for g in groups:
    y=g['labels'];assert sum(y)==100
    assert set(y)<={0,1} and len(y)==len(g['images'])==len(set(g['images']))
    assert len(g['scores'])==6 and set(methods)<=set(g['scores'])
    assert all(len(s)==len(y) and all(math.isfinite(v) for v in s) for s in g['scores'].values())
    image_set=set(g['images'])
    assert class_ids.setdefault(g['class_name'],image_set)==image_set
    assert len(y)-sum(y)==({'candle':100,'capsules':60}.get(g['class_name'],50))
    for ix,im in enumerate(g['images']):
        ids.add(im)
        for m,s in g['scores'].items(): assert s[ix]==raw[(g['class_name'],g['seed'],g['condition'],im)][m]
    base={k:g[k] for k in ['class_name','seed','condition']}
    for m,s in g['scores'].items():
        result=counts(y,s,g['thresholds'][m]); result['auroc']=auroc(y,s)
        old=native_csv[key(g,m)]
        for k,col in [('tp','TP'),('fp','FP'),('recall','recall'),('fpr','fpr'),('auroc','auroc')]:
            error=abs(result[k]-float(old[col]));maxerr=max(maxerr,error); assert error<1e-12
        native.append(dict(base,method=m,**result));checks+=1
        if m not in methods: continue
        result=oracle(y,s,.05);old=fixed_csv[key(g,m)+(.05,)]
        for k in ['tp','fp','recall','fpr']: assert abs(result[k]-float(old[k]))<1e-12
        fixed.append(dict(base,method=m,**result));checks+=1
        for alpha in [.02,.05]:
            rank=math.ceil(51*(1-alpha));t=cal[g['class_name'],g['seed'],m][rank-1]
            result=counts(y,s,t);old=normal_csv[key(g,m)+(alpha,)]
            for k in ['tp','fp','recall','fpr']: assert abs(result[k]-float(old[k]))<1e-12
            normal.append(dict(base,method=m,alpha=alpha,**result));checks+=1
assert len(ids)==960 and sum(len(g['labels']) for g in groups)==11520
assert (len(native),len(fixed),len(normal),checks)==(432,288,576,1296)
def macro(data,cols):
    out={}
    for r in data: out.setdefault(tuple(r[c] for c in cols),[]).append(r)
    return [dict(zip(cols,k),cells=len(v),**{f:statistics.mean(r[f] for r in v)*100 for f in ['recall','fpr']}) for k,v in out.items()]
def deltas(data,baseline):
    lut={key(r,r['method']):r for r in data};out=[]
    for r in data:
        if r['method']=='HiFusion':
            b=lut[key(r,baseline)];out.append(dict(r,delta=(r['recall']-b['recall'])*100))
    return out
d= deltas(fixed,'AD_P');dlo=deltas(fixed,'LoFusion')
case=[r for r in d if r['class_name']=='capsules' and r['condition']=='shift_12_m8']
pixel=rows(S/'evaluation/results/pixel_metrics.csv')
pixel_ag=[]
for m in ['W','HF','LF']:
    rr=[r for r in pixel if r['arm']==m]
    pixel_ag.append(dict(method=m,cells=len(rr),**{f:statistics.mean(float(r[f]) for r in rr)*100 for f in ['pixel_ap','aupro_005']}))
output={
 'status':'PASS', 'audit_date_client':'2026-10-24',
 'repo_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'source_publication_sha256':hashlib.sha256((P/'publication_manifest.json').read_bytes()).hexdigest(),
 'source_publication_git_refs':{k:publication_manifest[k] for k in ['source_checkout_commit','publication_base_commit']},
 'crop6_root_receipt_sha256':compact['root_receipt_sha256'],
 'scope':'Independent pure-Python per-image brute-force deterministic ROC and counts; no model forward, GPU, SSH or frozen-file changes.',
 'input_files_publication_hash_verified':len(hashes),'input_sha256':hashes,
 'rows_recomputed':dict(native_six_arms=len(native),oracle_cap_005_four_arms=len(fixed),normal_alpha_002_and_005_four_arms=len(normal),total=checks),
 'native_max_absolute_error':maxerr,
 'population':dict(unique_test_images=len(ids),cells=len(groups),test_judgments_per_method=sum(len(g['labels']) for g in groups),class_normal_counts={'candle':100,'capsules':60,'cashew':50,'chewinggum':50,'fryum':50,'pipe_fryum':50},anomaly_per_class=100),
 'aggregation':'Percent units; unweighted mean across 72 class x seed x condition cells. A class has equal weight regardless of test normal count. 18 cells per condition. All conditions and seeds repeat same 960 test image IDs.',
 'native_macro_percent':macro(native,['method']),
 'native_condition_macro_percent':macro(native,['condition','method']),
 'oracle_cap_005_macro_percent':macro(fixed,['method']),
 'oracle_cap_005_condition_macro_percent':macro(fixed,['condition','method']),
 'oracle_cap_005_HF_vs_AD_wins_ties_losses':{k:sum((r['delta']>1e-12 if k=='wins' else r['delta'] < -1e-12 if k=='losses' else abs(r['delta'])<=1e-12) for r in d) for k in ['wins','ties','losses']},
 'oracle_cap_005_HF_minus_LF_pp':statistics.mean(r['delta'] for r in dlo),
 'capsules_shift_oracle_delta_vs_AD_pp':dict(seed_values={r['seed']:r['delta'] for r in case},mean=statistics.mean(r['delta'] for r in case),sample_std=statistics.stdev(r['delta'] for r in case)),
 'normal_calibration_macro_percent':macro(normal,['method','alpha']),
 'normal_calibration_condition_macro_percent':macro(normal,['condition','method','alpha']),
 'pixel_csv_aggregation_only_percent':pixel_ag,
 'limitations':['Oracle cap uses test labels to select threshold; actual achieved FPR differs between methods despite shared cap.','Normal-only thresholds use clean50 rank ceil(51*(1-alpha)) and strict >, fixed for stress conditions; this can be deployed but alpha does not guarantee shifted FPR.','No independence across repeated seeds/conditions; these 960 images are development, not independent confirmation.','No new bootstrap, pixel heatmap metric recomputation, data/pixel model provenance regeneration, or new forward pass. Pixel numbers are table aggregation only.','Hi versus Lo controls detail at the same crop geometry but does not independently identify all causes of crop gains; whole versus crop also changes scale/context/token allocation.','K=4 is reference count only; each class also uses 50 normal-fit and 50 normal-threshold images.'],
}
out=args.output;out.write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({k:output[k] for k in ['status','input_files_publication_hash_verified','rows_recomputed','native_max_absolute_error','population','native_macro_percent','oracle_cap_005_macro_percent','oracle_cap_005_HF_vs_AD_wins_ties_losses','oracle_cap_005_HF_minus_LF_pp','capsules_shift_oracle_delta_vs_AD_pp','normal_calibration_macro_percent','pixel_csv_aggregation_only_percent']},indent=2))
