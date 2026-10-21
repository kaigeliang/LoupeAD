"""Freeze six-category metadata before model inference; materialize verified assets."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import sys
import tarfile
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from research.course.common import DATA, MANIFEST, PROTOCOL, save, sha, read
CLASSES = ['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']


def freeze():
    if PROTOCOL.exists() or MANIFEST.exists(): raise RuntimeError('Protocol already exists; no silent replacement')
    p = dict(version='course-p1p2-v1', decision='D031', classes=CLASSES,
        authorization='Complete P1/P2 on provided server to report-ready standard; push at milestones',
        seeds=[17,29,43], shots=[1,2,4,8], reference_sampling='nested random without replacement; class/seed keyed Python Random',
        normal_calibration_per_class=100, normal_validation_per_class=64, target_fpr=.05,
        geometry=dict(primary='square448 RGB bilinear all methods; backbone-specific normalization',evaluation='square448; official binary mask nearest; original component attrition counted',
                      ad_native='official bicubic short-edge448 then crop bottom/right to patch14 multiple',ac_native='official square518; CLIP normalization; layer24 DPAM20'),
        tracks=['common448','native_ad448','native_ac518'],
        ad=dict(backbone='dinov2_vits14',preprocess='agnostic',angles=list(range(0,360,45)),mask_pca_threshold=10,pca_seed=0,image_readout='masked native full-grid top1% floor minimum1',sigma=4,normalize='unit L2 features; 1NN normalized squared L2 /2'),
        ac=dict(backbone='ViT-L/14@336px',features_list=[24],dpam_layer=20,n_ctx=12,depth=9,t_n_ctx=4,sigma=4,image_readout='independent global normal/abnormal prompt probability',auxiliary_training='official MVTec-trained prompts transferred to VisA',target_references=0,calibration='extra100 target normals only for threshold track; raw ranking target-data-free'),
        template=dict(k=4,seed=17,registration='ECC Euclidean, grayscale downsample224, max60 eps1e-5; identity fallback',map='mean absolute RGB residual; Gaussian sigma4',readout='top1% map mean',normalization='RGB [0,1]'),
        ae=dict(seed=17,input_size=448,channels=[16,32,64,128],latent_channels=8,batch_size=16,max_epochs=150,min_epochs=30,patience=20,optimizer='Adam',lr=.001,weight_decay=.00001,loss='mean squared RGB reconstruction',checkpoint_selection='minimum held-out normal validation MSE only',map='mean squared RGB residual; Gaussian sigma4',readout='top1% map mean',augmentations='none'),
        evaluation=dict(image=['AUROC','AP','FPR','recall','FPR Wilson95'],pixel=['AUROC','AP','AUPRO@0.05','AUPRO@0.30'],region_connectivity=8,aupro='histogram approximation 65536 uniform score bins; bound checks and exact toy comparison',threshold='finite-sample normal order statistic ceil((n+1)*(1-alpha)); strict score > threshold',pixel_threshold='same order statistic on calibration normal map maxima',reported_std='sample std ddof1 across three reference selections',no_test_label_tuning=True),
        prior_exposure='Old four-category labelled pilot retained as development exposure. Official test benchmark includes exposed samples; no independent confirmation or Part3 validation claim.',
        source_pins='research/course/source_snapshots.json',training_scope='normal-only compact AE; foundation weights frozen; no ReMP',hardware_policy='single GPU; serial model jobs; separate CPU metrics; no third-party jobs terminated')
    save(PROTOCOL,p)
    rows=list(csv.DictReader((ROOT/'third_party/spot-diff/split_csv/1cls.csv').open()))
    old=read(ROOT/'research/outputs/p1_cpu_prep/selection_manifest.json')
    exposed={s['image']:s['role'] for s in old['samples']}
    specs={}; samples=[]
    for cls in CLASSES:
        train=sorted(r['image'] for r in rows if r['object']==cls and r['split']=='train')
        assert all(r['label']=='normal' for r in rows if r['image'] in train)
        rng=random.Random(f'course-p1p2-v1/{cls}/partition17'); rng.shuffle(train)
        historical=[x for x in old['classes'].get(cls,{}).get('calibration',[]) if x in train]
        calibration=historical+[x for x in train if x not in historical][:100-len(historical)]
        rest=[x for x in train if x not in calibration]
        validation=rest[:64]; fit=sorted(rest[64:]); refs={}
        for seed in p['seeds']:
            ordered=fit.copy();random.Random(f'course-p1p2-v1/{cls}/{seed}').shuffle(ordered)
            refs[str(seed)]={str(k):ordered[:k] for k in p['shots']}
        test=[r for r in rows if r['object']==cls and r['split']=='test']
        specs[cls]=dict(train=fit,validation=validation,calibration=calibration,references=refs,test=[r['image'] for r in test])
        for role, paths in [('train',fit),('validation',validation),('calibration',calibration)]:
            samples.extend(dict(image=x,class_name=cls,role=role,label=0,mask=None,prior_role=exposed.get(x)) for x in paths)
        samples.extend(dict(image=r['image'],class_name=cls,role='test',label=int(r['label']!='normal'),mask=r['mask'] or None,prior_role=exposed.get(r['image'])) for r in test)
        assert not(set(fit)&set(validation) or set(fit)&set(calibration) or set(validation)&set(calibration) or set(train)&{r['image'] for r in test})
    m=dict(protocol_sha256=sha(PROTOCOL),split_csv_sha256=sha(ROOT/'third_party/spot-diff/split_csv/1cls.csv'),classes=specs,samples=samples,counts={c:{r:sum(s['class_name']==c and s['role']==r for s in samples) for r in ['train','validation','calibration','test']} for c in CLASSES},prior_labelled_development_test_images=[s['image'] for s in samples if s['role']=='test' and s['prior_role']=='development_query'])
    save(MANIFEST,m); print(json.dumps(m['counts'],indent=2))


def extract():
    m=read(MANIFEST); assert m['protocol_sha256']==sha(PROTOCOL)
    archive=ROOT/'data/downloads/VisA_20220922.tar'
    assert sha(archive)=='2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362'
    wanted={s['image'] for s in m['samples']}|{s['mask'] for s in m['samples'] if s['mask']}
    found=set(); hashes=[]
    with tarfile.open(archive,'r:') as tar:
        for member in tar:
            name=member.name.removeprefix('./')
            if name not in wanted:continue
            assert member.isfile() and '..' not in Path(name).parts and not Path(name).is_absolute()
            dest=DATA/name;dest.parent.mkdir(parents=True,exist_ok=True)
            payload=tar.extractfile(member).read()
            if dest.exists(): assert hashlib.sha256(dest.read_bytes()).digest()==hashlib.sha256(payload).digest()
            else:dest.write_bytes(payload)
            found.add(name); hashes.append(dict(path=name,sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload)))
    assert found==wanted, wanted-found
    save(ROOT/'data/visa_course/materialization.json',dict(manifest_sha256=sha(MANIFEST),files=hashes,files_count=len(hashes),gt_decode_calls=0))
    print('Materialized',len(hashes),'verified files; no image decode')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['freeze','extract']);args=a.parse_args()
    freeze() if args.action=='freeze' else extract()
