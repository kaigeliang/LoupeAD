#!/usr/bin/env python3
"""Bounded CPU part-proxy diagnostic and label-hidden human review package.

prepare uses evaluation metadata ONLY to freeze case selection. proxy reads only
the blinded manifest and RGB; evaluate reads sealed proxy arrays and old GT-sidecar
intersections, never changes annotations. No encoder, GPU or detector fitting.
Run each stage separately: prepare -> proxy -> evaluate. Review UI is generated
from review.html; original data stays in ignored cache, compact receipts in outputs.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '2'
import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'research/outputs/semantic_qualification_v1'
CACHE = REPO / 'cache/semantic_qualification_v1'
SOURCE = REPO / 'research/outputs/local_response_diagnosis_v1/map_extract'
ROLE_NAMES = {
    'candle': {'0':'background', '1':'wax', '2':'wick_neighborhood_proxy', '255':'unknown'},
    'fryum': {'0':'background', '1':'outer_rim_proxy', '2':'spoke_proxy', '3':'hub_proxy', '255':'unknown'},
}


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def read(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return json.load(f)


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def identity(row):
    return tuple(row[k] for k in ('class_name','seed','condition','image'))


def prepare():
    """Freeze exactly31 unique images, plus separate source/label-free manifests."""
    assert not (OUT / 'cohort.json').exists(), 'Do not overwrite frozen cohort'
    protocol = read(OUT / 'protocol.json')
    ims = read(SOURCE / 'images.json.gz')
    matches = {identity(x): x for x in read(SOURCE / 'matches.json.gz')}
    selected = []
    for cls in protocol['classes']:
        groups = defaultdict(list)
        for row in ims:
            if (row['class_name'],row['seed'],row['condition']) != (cls,17,'clean'):
                continue
            if row['group'] == 'normal_fit':
                kind = 'normal_fit'
            elif row['group'] == 'test':
                m = matches[identity(row)]
                small = any(c['small'] for c in m['gt_components'])
                hit = any(c['small'] for b in m['blob_matches'] for c in b['gt_intersections'])
                kind = ('FP' if row['predictions']['HiFusion'] else 'TN') if m['label']==0 else (
                    'small_component_hit' if hit else 'small_component_miss' if small else 'other')
            else:
                continue
            groups[kind].append(row)
        for kind, budget in protocol['selection']['per_class'].items():
            rows = sorted(groups[kind], key=lambda r: sha_bytes(r['image'].encode()))
            if budget != 'all':
                assert len(rows) >= budget
                rows = rows[:budget]
            for row in rows:
                case_id = sha_bytes(('semantic-pilot-v1/'+row['image']).encode())[:12]
                selected.append(dict(case_id=case_id, class_name=cls, cohort=kind,
                    image=row['image'], seed=17, condition='clean', group=row['group'],
                    baseline_image_alarm=bool(row['predictions']['HiFusion'])))
    selected.sort(key=lambda r:r['case_id'])
    assert len(selected)==31 and len({x['image'] for x in selected})==31
    assert len({x['case_id'] for x in selected})==31
    rootspec = read(REPO/'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/protocol.json')
    source_files = rootspec['input_files']
    rawdir = CACHE/'raw'
    rawdir.mkdir(parents=True,exist_ok=True)
    # Whitelist paths from frozen source manifest, quote every remote shell argument.
    names = ['assets/rgb/'+r['image'] for r in selected]
    assert all(n in source_files and '..' not in Path(n).parts for n in names)
    remote = 'tar -C /mnt/data/kaigeliang/p3_native_crop6_v1_20261023 -cf - -- ' + ' '.join(map(shlex.quote,names))
    proc = subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','TAI',remote],stdout=subprocess.PIPE)
    extracted = subprocess.run(['tar','-xf','-','-C',str(rawdir)],stdin=proc.stdout,check=False)
    proc.stdout.close()
    assert proc.wait()==0 and extracted.returncode==0, 'RGB transfer failed'
    (CACHE/'review/assets').mkdir(parents=True,exist_ok=True)
    blinded = []
    for row in selected:
        rgbpath = rawdir/'assets/rgb'/row['image']
        row['source_rgb_sha256'] = sha(rgbpath)
        assert row['source_rgb_sha256']==source_files['assets/rgb/'+row['image']], 'RGB hash mismatch'
        im = Image.open(rgbpath).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)
        target = CACHE/'review/assets'/f"{row['case_id']}.png"
        im.save(target)
        row['canvas_sha256'] = sha(target)
        blinded.append(dict(case_id=row['case_id'],class_name=row['class_name'],
            canvas_sha256=row['canvas_sha256'],image=f"assets/{row['case_id']}.png"))
    write(OUT/'cohort.json',dict(protocol_sha256=sha(OUT/'protocol.json'),cases=selected,
        source_hashes={name:sha(SOURCE/name) for name in ('images.json.gz','blobs.json.gz','matches.json.gz')},
        design_exposure=protocol['design_exposure'],
        additional_design_images=sorted(set(protocol['design_exposure'])-{r['image'] for r in selected})))
    write(CACHE/'review/blinded.json',blinded)
    write(OUT/'blinded_manifest.json',blinded)
    print(json.dumps({'stage':'prepared','images':len(selected),'cohorts':dict(Counter(r['cohort'] for r in selected))}))


def largest_components(mask, count):
    cc,n = ndi.label(mask, np.ones((3,3)))
    sizes = np.bincount(cc.ravel())
    ids = sorted((i for i in range(1,n+1) if sizes[i]>=1000),key=lambda i:(-sizes[i],i))[:count]
    return [cc==i for i in ids]


def proxy_mask(rgb, cls):
    """Only RGB and class enter. Fixed geometric priors; NOT semantic recognition."""
    a = np.asarray(rgb,dtype=np.float32)
    yy,xx = np.mgrid[:448,:448]
    result = np.zeros((448,448),np.uint8)
    if cls=='candle':
        parts = largest_components(a.mean(2)>120,4)
        for part in parts:
            whole = ndi.binary_fill_holes(part)
            ys,xs = np.nonzero(whole)
            cx,cy = xs.mean(),ys.mean()
            rx,ry = (xs.max()-xs.min()+1)/2, (ys.max()-ys.min()+1)/2
            wick = ((xx-cx)/(.10*rx))**2 + ((yy-(cy+.12*ry))/(.28*ry))**2<=1
            result[whole]=1
            result[whole & wick]=2
    elif cls=='fryum':
        parts = largest_components((a[:,:,0]>1.15*a[:,:,1]) & (a[:,:,0]>120),1)
        for part in parts:
            outer = ndi.binary_fill_holes(part)
            ys,xs = np.nonzero(outer)
            cx,cy = (xs.max()+xs.min())/2,(ys.max()+ys.min())/2
            rx,ry = (xs.max()-xs.min()+1)/2,(ys.max()-ys.min()+1)/2
            r = np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
            result[part]=1
            result[part & (r<.72)]=2
            result[part & (r<.32)]=3
    else:
        raise ValueError(cls)
    foreground=result>0
    # Unknown on BOTH sides of all outer and hole interfaces. Distance in pixels.
    distance = np.where(foreground,ndi.distance_transform_edt(foreground),ndi.distance_transform_edt(~foreground))
    result[distance<=7]=255
    geometry=np.zeros_like(result)
    geometry[foreground]=2
    geometry[foreground & (ndi.distance_transform_edt(foreground)<=14)]=1
    geometry[result==255]=255
    return result,geometry


def perturb(mask, name, case_id):
    if name=='intact': return mask.copy()
    if name=='missing_one_part_unknown':
        out=mask.copy(); roles=sorted(set(map(int,np.unique(mask)))-{0,255})
        if roles: out[out==roles[int(case_id,16)%len(roles)]]=255
        return out
    if name.startswith('shift_'):
        _,axis,signed=name.split('_')
        amount=int(signed.replace('plus','').replace('minus','-'))
        shift=(0,amount) if axis=='x' else (amount,0)
        return ndi.shift(mask,shift,order=0,mode='constant',cval=255,prefilter=False)
    fg=(mask!=0)&(mask!=255)
    out=mask.copy()
    if name=='erode_fg7_unknown':
        out[fg & (ndi.distance_transform_edt(fg)<=7)]=255
    elif name=='dilate_fg7_unknown':
        # Newly claimed foreground is uncertain, never invent a semantic role.
        out[(~fg)&(ndi.distance_transform_edt(~fg)<=7)]=255
    else: raise ValueError(name)
    return out


def shuffled(mask,case_id):
    out=mask.copy();roles=sorted(set(map(int,np.unique(mask)))-{0,255})
    rng=np.random.default_rng(20261026+int(case_id,16))
    for src,dst in zip(roles,rng.permutation(roles)):
        out[mask==src]=dst
    return out


def rle(mask):
    flat=mask.ravel();starts=np.r_[0,np.flatnonzero(flat[1:]!=flat[:-1])+1]
    ends=np.r_[starts[1:],len(flat)]
    return [[int(flat[s]),int(e-s)] for s,e in zip(starts,ends)]


def proxy():
    assert not (OUT/'proxy_seal.json').exists(), 'Do not overwrite sealed proxies'
    began=time.perf_counter()
    # NO cohort/GT/blobs read here. Label-hidden manifest contains RGB identity only.
    blinded=read(CACHE/'review/blinded.json')
    masks={};annotations=[]; sheets=[]
    palette={0:(40,115,210),1:(245,175,35),2:(215,45,135),3:(40,190,120),255:(145,145,145)}
    for row in blinded:
        imagepath=CACHE/'review'/row['image'];assert sha(imagepath)==row['canvas_sha256']
        rgb=Image.open(imagepath).convert('RGB')
        part,geom=proxy_mask(rgb,row['class_name'])
        masks[row['case_id']+'_part']=part;masks[row['case_id']+'_geometry']=geom
        annotations.append(dict(case_id=row['case_id'],class_name=row['class_name'],
            status='RGB_RULE_PROXY_PENDING_MODEL_REVIEW',human_reviewed=False,
            roles=ROLE_NAMES[row['class_name']],mask_rle=rle(part),review_decision='pending',reviewer='',notes=''))
        colors=np.zeros((448,448,3),np.uint8)
        for value,color in palette.items():colors[part==value]=color
        overlay=Image.blend(rgb,Image.fromarray(colors),.38)
        tile=Image.new('RGB',(560,310),'white')
        tile.paste(rgb.resize((280,280)),(0,25));tile.paste(overlay.resize((280,280)),(280,25))
        ImageDraw.Draw(tile).text((8,6),row['case_id']+' / '+row['class_name'],fill='black')
        sheets.append(tile)
    (CACHE/'proxy').mkdir(exist_ok=True)
    np.savez_compressed(CACHE/'proxy/masks.npz',**masks)
    write(OUT/'proxy_annotations.json',annotations)
    for page,start in enumerate(range(0,len(sheets),6),1):
        sheet=Image.new('RGB',(1120,930),'white')
        for j,tile in enumerate(sheets[start:start+6]):sheet.paste(tile,((j%2)*560,(j//2)*310))
        sheet.save(CACHE/f'proxy/review_{page:02}.jpg')
    payload=[]
    for row,ann in zip(blinded,annotations):
        payload.append(dict(**ann,image_data='data:image/png;base64,'+base64.b64encode((CACHE/'review'/row['image']).read_bytes()).decode()))
    template=(REPO/'scripts/research/semantic_review.html').read_text()
    (CACHE/'review/index.html').write_text(template.replace('__PAYLOAD__',json.dumps(payload).replace('</','<\\/')))
    write(OUT/'proxy_seal.json',dict(status='SEALED_BEFORE_EVALUATION',human_gold=0,
        protocol_sha256=sha(OUT/'protocol.json'),blinded_manifest_sha256=sha(OUT/'blinded_manifest.json'),
        source_sha256=sha(__file__),annotations_sha256=sha(OUT/'proxy_annotations.json'),
        masks_sha256=sha(CACHE/'proxy/masks.npz'),page_sha256=sha(CACHE/'review/index.html'),
        cpu_seconds=time.perf_counter()-began,encoder_forwards=0,gpu_used=False))
    print('Sealed proxies and generated label-hidden review page for '+str(len(payload))+' images')


def auc(labels,scores,weights):
    labels=np.asarray(labels);scores=np.asarray(scores);weights=np.asarray(weights)
    pos=np.flatnonzero(labels==1);neg=np.flatnonzero(labels==0)
    if not len(pos) or not len(neg): return None
    pairs=weights[pos,None]*weights[neg][None,:]
    diff=scores[pos,None]-scores[neg][None,:]
    return float(np.sum(pairs*((diff>0)+.5*(diff==0)))/pairs.sum())


def loio(rows,role_key):
    """Image-balanced counts within class; whole original image excluded per fold."""
    counts=Counter(r['case_id'] for r in rows);pred=[]
    # Fixed ontology size, not the set of roles observed in the held-out image.
    role_count = 3 if role_key=='geometry' else (3 if rows and rows[0]['class_name']=='candle' else 4)
    for row in rows:
        role=row[role_key]
        if role==255 or role_key=='class_only': score=.5
        else:
            numer=np.ones(2);denom=np.full(2,role_count,dtype=float)
            for train in rows:
                if train['case_id']==row['case_id'] or train[role_key]==255: continue
                w=1/counts[train['case_id']];label=train['label']
                denom[label]+=w
                if train[role_key]==role: numer[label]+=w
            likelihood=numer/denom
            score=float(likelihood[1]/likelihood.sum())
        pred.append(dict(case_id=row['case_id'],blob_id=row['blob_id'],label=row['label'],
            score=score,weight=1/counts[row['case_id']],role=role))
    return auc([x['label'] for x in pred],[x['score'] for x in pred],[x['weight'] for x in pred]),pred


def evaluate():
    raise RuntimeError('Initial LOIO evaluation is frozen at commit 1ea7d6d; use corrected stage for current interpretation')


def _frozen_evaluate_reference():
    assert not (OUT/'results.json').exists(), 'Do not overwrite evaluated result'
    began=time.perf_counter();p=read(OUT/'protocol.json');seal=read(OUT/'proxy_seal.json')
    assert sha(OUT/'protocol.json')==seal['protocol_sha256']
    assert sha(OUT/'proxy_annotations.json')==seal['annotations_sha256']
    assert sha(CACHE/'proxy/masks.npz')==seal['masks_sha256']
    cases=read(OUT/'cohort.json');assert cases['protocol_sha256']==seal['protocol_sha256']
    for name,value in cases['source_hashes'].items():assert sha(SOURCE/name)==value
    blobs=defaultdict(list)
    for b in read(SOURCE/'blobs.json.gz'):blobs[identity(b)].append(b)
    matches={identity(r):r for r in read(SOURCE/'matches.json.gz')}
    masks=np.load(CACHE/'proxy/masks.npz',allow_pickle=False)
    allrows=[];gate=[];outputs=[];separability=[];distributions=[]
    for variant in p['perturbations']:
        rows=[]
        for case in cases['cases']:
            cid=case['case_id'];key=identity(case)
            part=perturb(masks[cid+'_part'],variant,cid)
            geom=perturb(masks[cid+'_geometry'],variant,cid)
            shuf=shuffled(part,cid)
            oldpart=masks[cid+'_part']
            bmatches={b['blob_id']:b for b in matches.get(key,{}).get('blob_matches',[])}
            hit_before=set();hit_after=set();removed=[];kept=[]
            for b in blobs[key]:
                x,y=b['peak_xy'];bid=b['blob_id'];bm=bmatches.get(bid,{})
                small={g['component_id'] for g in bm.get('gt_intersections',[]) if g['small']}
                x0,y0,x1,y1=b['bbox_xyxy']
                suppress=bool(np.all(part[y0:y1,x0:x1]==0))
                hit_before|=small
                if not suppress:hit_after|=small;kept.append(bid)
                else:removed.append(bid)
                row=dict(case_id=cid,class_name=case['class_name'],cohort=case['cohort'],
                    blob_id=bid,variant=variant,peak_xy=[x,y],class_only=0,
                    geometry=int(geom[y,x]),part_proxy=int(part[y,x]),shuffled_part_proxy=int(shuf[y,x]),
                    small_intersections=sorted(small),suppressed=suppress,
                    role_changed=bool(part[y,x]!=oldpart[y,x]))
                # Never label unrelated blobs on an anomalous image as true defects.
                if case['cohort']=='FP':row['label']=0;rows.append(row)
                elif case['cohort']=='small_component_hit' and small:row['label']=1;rows.append(row)
                allrows.append(row)
            gate.append(dict(case_id=cid,class_name=case['class_name'],cohort=case['cohort'],variant=variant,
                removed_blob_ids=removed,kept_blob_ids=kept,small_hit_before=sorted(hit_before),
                small_hit_after=sorted(hit_after),lost_small_components=sorted(hit_before-hit_after),
                unknown_pixel_fraction=float(np.mean(part==255))))
        for cls in p['classes']:
            cr=[r for r in rows if r['class_name']==cls]
            classcounts={str(label):len({r['case_id'] for r in cr if r['label']==label}) for label in (0,1)}
            for control in p['diagnostics']['controls']:
                value,pred=loio(cr,control)
                separability.append(dict(variant=variant,class_name=cls,control=control,auc=value,
                    distinct_images=classcounts,adequacy='INSUFFICIENT' if min(classcounts.values())<3 else 'DESCRIPTIVE_ONLY'))
                for r in pred:outputs.append(dict(**r,variant=variant,class_name=cls,control=control))
        for cls in p['classes']:
            for cohort in ('FP','small_component_hit'):
                cr=[r for r in rows if r['class_name']==cls and r['cohort']==cohort]
                distributions.append(dict(variant=variant,class_name=cls,cohort=cohort,blobs=len(cr),
                    roles=dict(Counter(str(r['part_proxy']) for r in cr)),
                    changed_peak_roles=sum(r['role_changed'] for r in cr)))
    summary=[]
    for variant in p['perturbations']:
        for cls in p['classes']:
            gr=[r for r in gate if r['variant']==variant and r['class_name']==cls]
            fp=[r for r in gr if r['cohort']=='FP']
            summary.append(dict(variant=variant,class_name=cls,
                fp_images=len(fp),fp_images_with_any_removed_blob=sum(bool(r['removed_blob_ids']) for r in fp),
                fp_blobs=sum(len(r['removed_blob_ids'])+len(r['kept_blob_ids']) for r in fp),
                fp_blobs_removed=sum(len(r['removed_blob_ids']) for r in fp),
                originally_hit_small_components=sum(len(r['small_hit_before']) for r in gr),
                lost_small_components=sum(len(r['lost_small_components']) for r in gr),
                mean_unknown_pixel_fraction=float(np.mean([r['unknown_pixel_fraction'] for r in gr]))))
    macro=[]
    for variant in p['perturbations']:
        for control in p['diagnostics']['controls']:
            vals=[r['auc'] for r in separability if r['variant']==variant and r['control']==control]
            macro.append(dict(variant=variant,control=control,macro_auc=None if any(v is None for v in vals) else float(np.mean(vals)),
                interpretation='DESCRIPTIVE_ONLY_INCLUDES_SPARSE_FRYUM'))
    write(OUT/'blob_roles.json',allrows);write(OUT/'component_retention.json',gate)
    write(OUT/'oof_predictions.json',outputs)
    result=dict(status='PROXY_DIAGNOSTIC_COMPLETE_CORRECT_SEMANTICS_UNVERIFIED',human_gold=0,
        images=len(cases['cases']),part_annotation_status='RGB_RULE_PROXY',
        image_scores_modified=False,gpu_used=False,encoder_forwards=0,
        separability=separability,macro_separability=macro,background_gate=summary,role_distributions=distributions,
        limits=['No human part labels; shape proxies are not semantic understanding.',
            'One fryum FP; class-stratified descriptive AUC is unstable, not acceptance.',
            'Label-selected previously exposed development cases; no generalization evidence.',
            'Supervised counting diagnostic only; not normal-only detector evaluation.',
            'Blob removal cannot establish image-level FPR or image recall changes.',
            'Unknown fallback preserves these alarms, but missed parts assigned background remain an untested parser failure.'],
        cpu_seconds=time.perf_counter()-began)
    write(OUT/'results.json',result)
    write(OUT/'evaluation_receipt.json',dict(status='COMPLETE',source_sha256=sha(__file__),
        protocol_sha256=sha(OUT/'protocol.json'),proxy_seal_sha256=sha(OUT/'proxy_seal.json'),
        outputs={name:sha(OUT/name) for name in ('results.json','blob_roles.json','component_retention.json','oof_predictions.json')}))
    print(json.dumps({'intact_gate':summary[:2],'intact_auc':macro[:4]},indent=2))


def verify_frozen():
    """Verify frozen Git source plus all current scientific input/output bindings."""
    amendment=read(OUT/'audit_amendment.json')
    for name,value in amendment['bindings'].items():
        assert sha(OUT/name)==value, 'Frozen input changed: '+name
    seal=read(OUT/'proxy_seal.json')
    source=subprocess.check_output(['git','show',amendment['frozen_commit']+':scripts/research/semantic_qualification.py'],cwd=REPO)
    assert sha_bytes(source)==seal['source_sha256']
    assert sha(OUT/'blinded_manifest.json')==seal['blinded_manifest_sha256']
    assert sha(CACHE/'review/index.html')==seal['page_sha256']
    assert sha(CACHE/'proxy/masks.npz')==seal['masks_sha256']
    er=read(OUT/'evaluation_receipt.json');assert er['source_sha256']==sha_bytes(source)
    for name,value in er['outputs'].items():assert sha(OUT/name)==value
    cohort=read(OUT/'cohort.json')
    for name,value in cohort['source_hashes'].items():assert sha(SOURCE/name)==value
    cases={r['case_id']:r for r in cohort['cases']}
    for row in read(OUT/'blinded_manifest.json'):
        assert row['canvas_sha256']==cases[row['case_id']]['canvas_sha256']
        assert sha(CACHE/'review'/row['image'])==row['canvas_sha256']
    return amendment


def lpo(rows,role_key):
    """Compare both classes with the same fitted likelihood in every image pair."""
    images={label:sorted({r['case_id'] for r in rows if r['label']==label}) for label in (0,1)}
    if min(map(len,images.values()))<2:
        return None,[], 'NOT_ESTIMABLE_NO_OTHER_IMAGE_OF_EACH_CLASS'
    role_count=3 if role_key=='geometry' else (3 if rows[0]['class_name']=='candle' else 4)
    counts=Counter(r['case_id'] for r in rows);pairs=[]
    for negative in images[0]:
        for positive in images[1]:
            excluded={negative,positive}
            training=[r for r in rows if r['case_id'] not in excluded]
            hist=np.ones((2,role_count));denom=np.full(2,role_count,dtype=float)
            for row in training:
                role=row[role_key]
                if role==255:continue
                w=1/counts[row['case_id']]
                hist[row['label'],role]+=w;denom[row['label']]+=w
            likelihood=hist/denom[:,None]
            def score(row):
                role=row[role_key]
                if role==255 or role_key=='class_only':return .5
                return float(likelihood[1,role]/likelihood[:,role].sum())
            neg=[r for r in rows if r['case_id']==negative]
            pos=[r for r in rows if r['case_id']==positive]
            ns=[score(r) for r in neg];ps=[score(r) for r in pos]
            value=auc([0]*len(ns)+[1]*len(ps),ns+ps,[1/len(ns)]*len(ns)+[1/len(ps)]*len(ps))
            pairs.append(dict(negative_case=negative,positive_case=positive,auc=value,
                negative_scores=ns,positive_scores=ps,
                training_image_ids=sorted({r['case_id'] for r in training})))
    return float(np.mean([p['auc'] for p in pairs])),pairs,'DESCRIPTIVE_ONLY'


def corrected():
    assert not (OUT/'corrected_diagnostics.json').exists(), 'Do not overwrite correction'
    amendment=verify_frozen();results=[];allpairs=[]
    rows=read(OUT/'blob_roles.json');protocol=read(OUT/'protocol.json')
    for variant in protocol['perturbations']:
        for cls in protocol['classes']:
            selected=[r for r in rows if r['variant']==variant and r['class_name']==cls and 'label' in r]
            for control in protocol['diagnostics']['controls']:
                value,pairs,status=lpo(selected,control)
                results.append(dict(variant=variant,class_name=cls,control=control,auc=value,status=status,image_pairs=len(pairs)))
                for pair in pairs:allpairs.append(dict(**pair,variant=variant,class_name=cls,control=control))
    masks=np.load(CACHE/'proxy/masks.npz',allow_pickle=False)
    cases=read(OUT/'cohort.json')['cases'];blobs=defaultdict(list)
    for b in read(SOURCE/'blobs.json.gz'):blobs[identity(b)].append(b)
    matches={identity(r):r for r in read(SOURCE/'matches.json.gz')}
    miss=[]
    for case in cases:
        cid=case['case_id'];mask=masks[cid+'_part'];changed=perturb(mask,'missing_one_part_unknown',cid)
        changed[(mask!=255)&(changed==255)]=0
        key=identity(case);bm={b['blob_id']:b for b in matches.get(key,{}).get('blob_matches',[])}
        before=set();after=set();removed=[]
        for b in blobs[key]:
            small={c['component_id'] for c in bm.get(b['blob_id'],{}).get('gt_intersections',[]) if c['small']}
            before|=small;x0,y0,x1,y1=b['bbox_xyxy']
            if np.all(changed[y0:y1,x0:x1]==0):removed.append(b['blob_id'])
            else:after|=small
        miss.append(dict(case_id=cid,class_name=case['class_name'],cohort=case['cohort'],
            removed_blob_ids=removed,small_hit_before=sorted(before),lost_small_components=sorted(before-after)))
    summary=[]
    for cls in protocol['classes']:
        group=[r for r in miss if r['class_name']==cls];fp=[r for r in group if r['cohort']=='FP']
        summary.append(dict(class_name=cls,fp_blobs_removed=sum(len(r['removed_blob_ids']) for r in fp),
            fp_images_with_any_removed_blob=sum(bool(r['removed_blob_ids']) for r in fp),
            originally_hit_small_components=sum(len(r['small_hit_before']) for r in group),
            lost_small_components=sum(len(r['lost_small_components']) for r in group)))
    write(OUT/'corrected_diagnostics.json',dict(status='QUALIFICATION_ONLY_NO_SEMANTIC_BENEFIT_ESTABLISHED',
        source_sha256=sha(__file__),amendment_sha256=sha(OUT/'audit_amendment.json'),
        original_loio_status=amendment['original_loio_status'],paired_lpo=results,
        missing_part_as_background=summary,missing_part_cases=miss,human_gold=0,gpu_used=False))
    write(OUT/'paired_lpo_predictions.json',allpairs)
    print(json.dumps(dict(intact=[r for r in results if r['variant']=='intact'],silent_missing=summary),indent=2))


def review():
    verify_frozen()
    blinded=read(OUT/'blinded_manifest.json');annotations=read(OUT/'proxy_annotations.json')
    fingerprint=sha_bytes((sha(OUT/'protocol.json')+sha(OUT/'blinded_manifest.json')).encode())
    by_id={r['case_id']:r for r in blinded};payload=[]
    for ann in annotations:
        row=by_id[ann['case_id']]
        payload.append(dict(**ann,canvas_sha256=row['canvas_sha256'],
            protocol_sha256=sha(OUT/'protocol.json'),review_fingerprint=fingerprint,
            image_data='data:image/png;base64,'+base64.b64encode((CACHE/'review'/row['image']).read_bytes()).decode()))
    template=(REPO/'scripts/research/semantic_review.html').read_text()
    page=CACHE/'review/annotate.html'
    page.write_text(template.replace('__PAYLOAD__',json.dumps(payload).replace('</','<\\/')))
    write(OUT/'review_package_receipt.json',dict(status='READY_FOR_HUMAN_REVIEW',human_gold=0,
        fingerprint=fingerprint,canvas_count=len(payload),source_sha256=sha(__file__),
        template_sha256=sha(REPO/'scripts/research/semantic_review.html'),page_sha256=sha(page),
        protocol_sha256=sha(OUT/'protocol.json'),blinded_manifest_sha256=sha(OUT/'blinded_manifest.json'),
        annotation_sha256=sha(OUT/'proxy_annotations.json'),page=str(page.relative_to(REPO))))
    print('Review page ready: '+str(page))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','proxy','evaluate','corrected','review'])
    args=parser.parse_args()
    globals()[args.stage]()


if __name__=='__main__':main()
