"""Bounded official qualification -> signed cache admission -> fixed four-class pilot.

Run only in a new output directory with an explicitly frozen contract. Never full-run.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

os.environ.setdefault('XFORMERS_DISABLED','1')
import cv2
import faiss
import numpy as np
from PIL import Image
import torch
from core import (bank,boxes,distances,finish_maps,keep_mask,local_map,low_detail,
                  rgb_prepare,template_map,top1,whole_map)

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT/'research/course/crop_fusion_v2'
CONTRACT = ROOT/'research/outputs/crop_fusion_pilot_v1/contract.json'
BASE = Path('/data/disk1/home/kgliang033/projects')
ORIGINAL = BASE/'aiaa3201'
MVT = BASE/'aiaa3201-mvtec-ad-baselines'
OLD_RUN = MVT/'runs/course_p1p2_mvtec_ad_v1'
CACHE = OLD_RUN/'features/native_ad448'
DATA = {'visa_old':ORIGINAL/'data/visa_course/raw',
        'visa_new':BASE/'aiaa3201-member-b-baselines/data/visa12/raw',
        'mvtec_ad':MVT/'data/mvtec_ad/raw'}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def arrsha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text())


def save(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def key(ds,image,angle=0,view='whole'):
    return hashlib.sha256(f'{ds}|{image}|{angle}|{view}'.encode()).hexdigest()[:24]


class Run:
    def __init__(self,output,amendment=None):
        self.out=output
        self.out.mkdir(parents=True,exist_ok=False)
        self.start=time.monotonic();self.views=0;self.reused=0
        self.p=read(PARENT/'protocol.json');self.m=read(PARENT/'selection_manifest.json')
        self.c=read(CONTRACT);self.accept={};self.asset_hashes={};self.phase='preflight';self.last_disk_check=0
        self.trace=[];self.oracle_masks=[];self.verified=set();self.amendment=read(amendment) if amendment else None
        self.resume_features=0;self.prior_view_upper=0;self.amendment_path=amendment
        assert sha(PARENT/'protocol.json')==self.c['parent_protocol_sha256']
        assert sha(PARENT/'selection_manifest.json')==self.c['parent_manifest_sha256']
        self.source_receipt=self.verify_sources()
        save(self.out/'source_receipt.json',self.source_receipt)
        save(self.out/'contract.json',self.c)
        torch.set_num_threads(6);faiss.omp_set_num_threads(6);cv2.setNumThreads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.manual_seed(0);np.random.seed(0)
        self.load_model()
        if self.amendment:self.resume()

    def resume(self):
        import shutil
        a=self.amendment;prior=Path(a['prior_output'])
        assert a['parent_contract_sha256']==sha(CONTRACT)
        for name,h in a['prior_receipts'].items():assert sha(prior/name)==h,(name,'resume receipt')
        previous=read(prior/'source_receipt.json')
        for field in ['protocol_sha256','manifest_sha256','contract_sha256','weight','dino_commit','environment']:
            assert self.source_receipt[field]==previous[field],field
        interrupt=read(prior/'interruption_receipt.json')
        assert interrupt['test_maps']==0 and not interrupt['invalid']
        for name in ['official_qualification.json','cache_qualification.json']:
            shutil.copyfile(prior/name,self.out/name)
        assert read(self.out/'official_qualification.json')['status']=='PASS'
        cache=read(self.out/'cache_qualification.json')
        assert cache['status']=='PASS_AUDIT_COMPLETED'
        self.accept=cache['accepted'];self.prior_view_upper=interrupt['forward_upper_bound']
        self.views=self.prior_view_upper
        self.start=time.monotonic()-(time.time()-a['conservative_workflow_start_unix'])
        (self.out/'features').mkdir()
        for name,h in interrupt['valid_feature_files'].items():
            src=prior/'features'/name;assert sha(src)==h
            (self.out/'features'/name).symlink_to(src)
        self.resume_features=len(interrupt['valid_feature_files'])
        save(self.out/'execution_amendment.json',a)
        save(self.out/'resume_receipt.json',dict(status='PASS_SIGNED_NORMAL_ONLY_RESUME',prior= str(prior),
             feature_count=self.resume_features,forward_upper_carried=self.views,
             budget_deadline_unix=a['conservative_workflow_start_unix']+self.c['budget']['wall_seconds'],
             source_receipt_sha256=sha(self.out/'source_receipt.json'),prior_receipt_sha256=a['prior_receipts']))
        self.check()

    def local_gpu_qualification(self):
        self.phase='local_gpu_qualification';rows=[];map_errors=[]
        for sc in self.c['scope']:
            ds,cls=sc['dataset'],sc['class_name'];image=sc['calibration'][0]
            rgb=self.rgb(ds,image);whole,g=self.features(ds,image)
            keep=keep_mask(whole,g,self.spec(ds,cls)['official_query_masking'])
            for mode in ['hi','lo']:
                fs=[self.features(ds,r,ang,f'{mode}:{vi}')[0] for r in sc['reference'] for vi in range(4) for ang in range(0,360,45)]
                idx=bank(fs,gpu=True);del fs
                cpu_maps=[];gpu_maps=[]
                for vi in range(4):
                    f,g=self.features(ds,image,view=f'{mode}:{vi}')
                    cpu=distances(idx.cpu,f,g);self.check();gpu=distances(idx,f,g);self.check()
                    err=float(np.abs(cpu-gpu).max());assert err<=2e-5,(ds,cls,mode,vi,err)
                    folder=self.out/'gpu_qualification';folder.mkdir(exist_ok=True)
                    path=folder/f'{ds}_{cls}_{mode}_{vi}.npz'
                    np.savez(path,cpu=cpu,gpu=gpu)
                    rows.append(dict(dataset=ds,class_name=cls,image=image,mode=mode,crop=vi,max_abs=err,array_sha256=sha(path),path=str(path.relative_to(self.out))))
                    cpu_maps.append(cpu);gpu_maps.append(gpu)
                a=local_map(cpu_maps,rgb.shape[:2],keep);b=local_map(gpu_maps,rgb.shape[:2],keep)
                from scipy.ndimage import gaussian_filter
                a=gaussian_filter(a,4);b=gaussian_filter(b,4)
                maperr=float(np.abs(a-b).max());scoreerr=abs(top1(a)-top1(b))
                assert maperr<=2e-5 and scoreerr<=2e-5
                map_errors.append(dict(dataset=ds,class_name=cls,mode=mode,map_max=maperr,score_abs=scoreerr))
                del idx
            print('GPU_SEARCH_QUALIFIED',ds,cls,'views',self.views,flush=True)
        assert len(rows)==32
        save(self.out/'gpu_qualification.json',dict(status='PASS',rows=rows,map_errors=map_errors,tolerance=2e-5,
             scope='All four pilot classes, first normal cal, every hi/lo crop; whole remains CPU FAISS. Before any test inference.'))

    def verify_sources(self):
        official=ORIGINAL/'third_party/AnomalyDINO'
        for p,h in self.p['official_source_files_sha256'].items():assert sha(official/p)==h,p
        snapshots=read(ROOT/'research/course/source_snapshots.json')
        tree_receipt={}
        for repo,expected in [('AnomalyDINO',self.p['official_source_commit']),('dinov2',self.p['dinov2_source_commit'])]:
            pin=snapshots[repo];assert pin['commit']==expected
            source=ORIGINAL/'third_party'/repo
            actual={p:sha(source/p) for p in pin['files']}
            assert actual==pin['files'],repo
            # Server stores vendored trees without .git; never resolve an enclosing repository HEAD.
            python_files={str(p.relative_to(source)) for p in source.rglob('*.py')}
            assert python_files.issubset(set(pin['files'])),(repo,'unexpected Python source')
            tree_receipt[repo]=dict(pinned_commit=expected,files=actual,verification='all pinned file bytes; vendored tree without git metadata')
        assert sha(ORIGINAL/'weights/dinov2_vits14_pretrain.pth')==self.p['weight_expected_sha256']
        env={n:importlib.metadata.version(n) for n in ['torch','torchvision','numpy','Pillow','scipy','scikit-learn','faiss-cpu']}
        try:env['opencv-python']=importlib.metadata.version('opencv-python')
        except importlib.metadata.PackageNotFoundError:env['opencv-python']='NOT_INSTALLED_AS_THIS_DISTRIBUTION'
        return dict(protocol_sha256=sha(PARENT/'protocol.json'),manifest_sha256=sha(PARENT/'selection_manifest.json'),contract_sha256=sha(CONTRACT),
                    execution_amendment_sha256=sha(self.amendment_path) if self.amendment_path else None,
                    files={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'scripts/crop_fusion').glob('*.py'))},
                    official_files=self.p['official_source_files_sha256'],source_trees=tree_receipt,dino_commit=self.p['dinov2_source_commit'],weight=self.p['weight_expected_sha256'],environment=env,
                    cv2=cv2.__version__,gpu=torch.cuda.get_device_name(0),resource_snapshot=subprocess.check_output(['nvidia-smi'],text=True),scope='shared, not isolated latency')

    def check(self):
        b=self.c['budget']
        if self.views>=b['encoder_views'] or time.monotonic()-self.start>b['wall_seconds']:
            raise RuntimeError('Frozen encoder/wall budget reached')
        if torch.cuda.max_memory_allocated()>b['gpu_peak_gib']*2**30:raise RuntimeError('GPU budget')
        if time.monotonic()-self.last_disk_check>30:
            roots=[self.out]+([Path(self.amendment['prior_output'])] if self.amendment else [])
            size=sum(p.stat().st_size for root in roots for p in root.rglob('*') if p.is_file() and not p.is_symlink())
            if size>b['new_disk_gib']*2**30:raise RuntimeError('Disk budget')
            self.last_disk_check=time.monotonic()
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>b['host_ram_gib']*2**30:raise RuntimeError('Host RAM budget')

    def load_model(self):
        sys.path[:0]=[str(ORIGINAL/'third_party/dinov2'),str(ORIGINAL/'third_party/AnomalyDINO')]
        from dinov2.hub.backbones import dinov2_vits14
        from src.backbones import DINOv2Wrapper
        from src.utils import rotate_image
        from unittest.mock import patch
        # Execute the original wrapper initialization/transform; only avoid an unpinned network load.
        def local_load(repo,name,*args,**kwargs):
            assert repo=='facebookresearch/dinov2' and name=='dinov2_vits14'
            net=dinov2_vits14(pretrained=False)
            net.load_state_dict(torch.load(ORIGINAL/'weights/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True),strict=True)
            return net.eval().requires_grad_(False)
        with patch('torch.hub.load',local_load):self.model=DINOv2Wrapper('dinov2_vits14','cuda:0',448,False)
        self.rotate=rotate_image
        self.original_extract=self.model.extract_features
        self.original_mask=self.model.compute_background_mask
        def extract(t):
            self.check();f=self.original_extract(t);self.views+=1
            if self.phase=='oracle':self.trace.append((arrsha(t.numpy()),f.copy()))
            return f
        def mask(f,grid,*args,**kwargs):
            np.random.seed(0)
            m=self.original_mask(f,grid,*args,**kwargs)
            if self.phase=='oracle':self.oracle_masks.append(m.copy())
            return m
        self.model.extract_features=extract;self.model.compute_background_mask=mask

    def spec(self,ds,cls):return self.m['datasets'][ds]['classes'][cls]

    def path(self,ds,image):
        if ds=='mvtec_ad':return DATA[ds]/image
        a=DATA['visa_old']/image
        return a if a.exists() else DATA['visa_new']/image

    def rgb(self,ds,image):
        p=self.path(ds,image);asset=self.spec(ds,image.split('/')[0])['expected_assets'][image]
        tag=(ds,image)
        if tag not in self.verified:
            got=sha(p);assert got==asset['image_sha256'],(ds,image,'hash')
            self.verified.add(tag);self.asset_hashes[f'{ds}:{image}']=got
        x=cv2.cvtColor(cv2.imread(str(p),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        assert list(x.shape[1::-1])==asset['size_wh']
        return x

    def features(self,ds,image,angle=0,view='whole',fresh=False):
        x=self.rgb(ds,image)
        if view!='whole':
            mode,num=view.split(':')
            if mode=='lo':x=low_detail(x,self.model.transform.transforms[0])
            x0,y0,x1,y1=boxes(x.shape[:2])[int(num)];x=x[y0:y1,x0:x1]
        x=self.rotate(x,angle) if angle else x
        t,g=self.model.prepare_image(x)
        tag=key(ds,image,angle,view);pth=self.out/'features'/f'{tag}.npz'
        if not fresh and pth.exists():
            with np.load(pth,allow_pickle=False) as z:
                assert str(z['input_sha256'])==arrsha(t.numpy())
                return z['features'].copy(),tuple(z['grid'])
        cache_key=hashlib.sha256((image+'|'+str(angle)).encode()).hexdigest()[:20]
        use_cache=not fresh and ds=='mvtec_ad' and view=='whole' and cache_key in self.accept
        if use_cache:
            entry=self.accept[cache_key]
            assert sha(CACHE/f'{cache_key}.npz')==entry['array_sha256']
            assert arrsha(t.numpy())==entry['input_sha256']
            with np.load(CACHE/f'{cache_key}.npz',allow_pickle=False) as z:f=z['features'].copy();assert tuple(z['grid'])==tuple(g)
            self.reused+=1
        else:f=self.model.extract_features(t)
        assert f.dtype==np.float32 and np.isfinite(f).all() and len(f)==int(np.prod(g))
        if not fresh:
            pth.parent.mkdir(exist_ok=True)
            np.savez(pth,features=f,grid=g,input_sha256=arrsha(t.numpy()))
        return f,g

    def official_qualification(self):
        from src.detection import run_anomaly_detection
        from src.utils import dists2map
        from src.post_eval import mean_top1p
        import tifffile
        rows=[]
        for ds,d in self.m['datasets'].items():
            for cls,s in d['classes'].items():
                for k in [1,4]:
                    stem=self.out/'qualification'/ds/cls/f'k{k}'
                    view=stem/'dataset';train=view/cls/'train/good';test=view/cls/'test/good'
                    train.mkdir(parents=True);test.mkdir(parents=True)
                    refs=s['references'][str(k)]['0'];queries=s['calibration'][:2]
                    for image in refs:
                        self.rgb(ds,image);(train/Path(image).name).symlink_to(self.path(ds,image))
                    for image in queries:
                        self.rgb(ds,image);(test/Path(image).name).symlink_to(self.path(ds,image))
                    self.phase='oracle';self.trace=[];self.oracle_masks=[]
                    scores,_,_=run_anomaly_detection(self.model,cls,str(view),k,{cls:[]},str(stem/'official'),
                        masking=s['official_query_masking'],mask_ref_images=False,rotation=True,
                        faiss_on_cpu=True,seed=0,save_patch_dists=True,save_tiffs=True)
                    trace=self.trace;masklist=self.oracle_masks;self.trace=[];self.oracle_masks=[];self.phase='qualification'
                    j=0;bs=[];errs=[]
                    for image in refs:
                        x=self.rgb(ds,image)
                        for angle in range(0,360,45):
                            t,g=self.model.prepare_image(self.rotate(x,angle))
                            f=self.model.extract_features(t)
                            assert arrsha(t.numpy())==trace[j][0]
                            errs.append(float(np.abs(f-trace[j][1]).max()));j+=1;bs.append(f)
                    idx=bank(bs);del bs
                    for qi,image in enumerate(queries):
                        x=self.rgb(ds,image);t,g=self.model.prepare_image(x);f=self.model.extract_features(t)
                        assert arrsha(t.numpy())==trace[j][0]
                        errs.append(float(np.abs(f-trace[j][1]).max()));j+=1
                        keep=keep_mask(f,g,s['official_query_masking'])
                        # Official calls false reference masks too. Unmasked query bypasses mask call.
                        oracle_keep=masklist[k*8+qi].reshape(g) if s['official_query_masking'] else np.ones(g,bool)
                        assert np.array_equal(keep,oracle_keep),(ds,cls,'mask')
                        dist=distances(idx,f,g,keep)
                        rawpth=stem/'official/anomaly_maps/seed=0'/cls/'test/good'/Path(image).stem
                        oracle_d=np.load(str(rawpth)+'.npy');oracle_map=tifffile.imread(str(rawpth)+'.tiff')
                        amap=dists2map(dist,x.shape)
                        error=dict(features_max=max(errs),distance_max=float(np.abs(dist-oracle_d).max()),
                                   map_max=float(np.abs(amap-oracle_map).max()),score_abs=abs(top1(dist)-scores['good/'+Path(image).name]))
                        assert max(error.values())<=2e-5,(ds,cls,k,error)
                        assert abs(top1(dist)-mean_top1p(dist.flatten()))<=2e-5
                        np.savez(stem/f'query{qi}_comparison.npz',candidate=dist,oracle=oracle_d,keep=keep,oracle_keep=oracle_keep,features=f,oracle_features=trace[j-1][1])
                        rows.append(dict(dataset=ds,class_name=cls,k=k,image=image,keep_equal=True,errors=error))
                    assert j==len(trace)
                    del trace,idx
                save(self.out/'official_qualification.json',dict(status='RUNNING',rows=rows,views=self.views))
                print('QUALIFIED',ds,cls,'views',self.views,flush=True)
        assert len(rows)==108 and self.views==2376
        save(self.out/'official_qualification.json',dict(status='PASS',rows=rows,views=self.views,tolerance=2e-5,source=self.source_receipt))

    def cache_qualification(self):
        self.phase='cache_qualification'
        audit=read(PARENT/'cache_reuse_audit.json');identity=read(OLD_RUN/'run_identity.json')
        env=self.source_receipt['environment']
        matched={n:env[n]==identity['environment'][n] for n in ['torch','torchvision','numpy','Pillow','scipy','faiss-cpu','opencv-python']}
        identity_body={k:v for k,v in identity.items() if k!='identity_sha256'}
        assert hashlib.sha256(json.dumps(identity_body,sort_keys=True,separators=(',',':')).encode()).hexdigest()==identity['identity_sha256']
        # Verify legacy raw-extractor and loader rather than assuming a filename establishes lineage.
        code_checks={}
        for name in ['scripts/mvtec_ad/run_baselines.py','research/course/mvtec_ad_baselines/models.py','scripts/p1/run_diagnostic.py']:
            code_checks[name]=sha(MVT/name)==identity['input_code_weight_sha256'][name]
        weight_match=identity['input_code_weight_sha256']['weights/dinov2_vits14_pretrain.pth']==self.p['weight_expected_sha256']
        snapshots=read(MVT/'research/course/source_snapshots.json')
        tree_checks={}
        for repo in ['AnomalyDINO','dinov2']:
            actual={p:sha(ORIGINAL/'third_party'/repo/p) for p in snapshots[repo]['files']}
            signed=hashlib.sha256(json.dumps(actual,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            tree_checks[repo]=signed==identity['input_code_weight_sha256']['official_source_tree/'+repo]
        global_ok=all(matched.values()) and all(code_checks.values()) and all(tree_checks.values()) and weight_match
        probe_manifest=read(CONTRACT.parent/'cache_probe_manifest.json')
        assert sha(CONTRACT.parent/'cache_probe_manifest.json')==self.c['cache_probe_manifest_sha256']
        receipts=[];probes=[];rejected_classes=[]
        for cls,cs in audit['inventory']['classes']['mvtec_ad'].items():
            entries=cs['present_view_keys'];eligible=[]
            for entry in entries:
                image=entry['image'];angle=entry['angle'];ck=entry['key'];meta=CACHE/f'{ck}.json';array=CACHE/f'{ck}.npz'
                assert sha(meta)==entry['metadata_sha256'] and sha(array)==entry['declared_array_sha256']
                info=read(meta)
                assert info['identity_sha256']==identity['identity_sha256']
                assert info['image']==image and info['angle']==angle and info['array_sha256']==entry['declared_array_sha256']
                cv=self.rgb('mvtec_ad',image)
                pil=np.asarray(Image.open(self.path('mvtec_ad',image)).convert('RGB')).copy()
                rgb_equal=np.array_equal(cv,pil)
                cv=self.rotate(cv,angle) if angle else cv;pil=self.rotate(pil,angle) if angle else pil
                tc,gc=self.model.prepare_image(cv);tp,gp=self.model.prepare_image(pil)
                tensor_equal=torch.equal(tc,tp) and tuple(gc)==tuple(gp)
                with np.load(array,allow_pickle=False) as z:
                    f=z['features'];valid=f.dtype==np.float32 and np.isfinite(f).all() and f.shape==(int(np.prod(gc)),384) and tuple(z['grid'])==tuple(gc)
                e=dict(image=image,angle=angle,key=ck,array_sha256=sha(array),metadata_sha256=sha(meta),input_sha256=arrsha(tc.numpy()),
                       rgb_equal=rgb_equal,tensor_equal=tensor_equal,valid=bool(valid),global_identity=global_ok)
                receipts.append(e)
                if global_ok and rgb_equal and tensor_equal and valid:eligible.append(e)
            # Fixed normal-only technical probes; never test or fit data.
            selected=[e for e in probe_manifest['probes'] if e['class_name']==cls]
            eligible_keys={e['key'] for e in eligible}
            ok=len(selected)==2 and all(e['key'] in eligible_keys for e in selected)
            for e in selected:
                f,g=self.features('mvtec_ad',e['image'],e['angle'],fresh=True)
                with np.load(CACHE/f"{e['key']}.npz",allow_pickle=False) as z:old=z['features'].copy()
                err=float(np.abs(f-old).max());a=f.copy();b=old.copy();faiss.normalize_L2(a);faiss.normalize_L2(b)
                normalized=float(np.abs(a-b).max());passed=max(err,normalized)<=2e-5
                probes.append(dict(class_name=cls,image=e['image'],angle=e['angle'],raw_max=err,normalized_max=normalized,pass_=passed))
                ok &= passed
            if ok:
                self.accept.update({e['key']:e for e in eligible})
            else:rejected_classes.append(cls)
            print('CACHE',cls,'admitted',len(eligible) if ok else 0,flush=True)
        assert len(receipts)==2090 and len(probes)<=30
        save(self.out/'cache_qualification.json',dict(status='PASS_AUDIT_COMPLETED',accepted_count=len(self.accept),rejected_classes=rejected_classes,
              environment_match=matched,code_match=code_checks,source_tree_match=tree_checks,weight_match=weight_match,legacy_identity=identity,
              entries=receipts,probes=probes,accepted=self.accept,views=self.views,
              caveat='Numerical probes cover two normal views per class, not all candidate feature values. Every admitted view has exact RGB/input and signed provenance. Reject classes on probe failures.'))

    def pilot(self):
        assert read(self.out/'official_qualification.json')['status']=='PASS'
        assert read(self.out/'cache_qualification.json')['status']=='PASS_AUDIT_COMPLETED'
        if self.amendment:assert read(self.out/'gpu_qualification.json')['status']=='PASS'
        self.phase='pilot';rows=[];thresholds={};map_index=[]
        (self.out/'maps').mkdir()
        for scope in self.c['scope']:
            ds,cls=scope['dataset'],scope['class_name'];s=self.spec(ds,cls)
            indices={};bank_stats={}
            for mode,views in [('whole',['whole']),('hi',[f'hi:{i}' for i in range(4)]),('lo',[f'lo:{i}' for i in range(4)])]:
                features=[self.features(ds,image,angle,v)[0] for image in scope['reference'] for v in views for angle in range(0,360,45)]
                indices[mode]=bank(features,gpu=bool(self.amendment) and mode!='whole');bank_stats[mode]=dict(tokens=int(indices[mode].ntotal),bytes=int(indices[mode].ntotal*384*4));del features
            templates=[rgb_prepare(self.rgb(ds,r),self.model.transform.transforms[0]) for r in scope['reference']]
            classrows=[]
            for ni,image in enumerate(scope['calibration']+scope['test']):
                self.check();rgb=self.rgb(ds,image);hw=rgb.shape[:2]
                f,g=self.features(ds,image);keep=keep_mask(f,g,s['official_query_masking']);d=distances(indices['whole'],f,g,keep)
                w=whole_map(d,hw);ls={}
                for mode in ['hi','lo']:
                    crops=[]
                    for vi in range(4):
                        f,g=self.features(ds,image,view=f'{mode}:{vi}');crops.append(distances(indices[mode],f,g))
                    ls[mode]=local_map(crops,hw,keep)
                maps=finish_maps(w,ls['hi'],ls['lo'])
                maps['W_map_top1']=maps['AD_official']
                maps['Template'],chosen,resized=template_map(rgb_prepare(rgb,self.model.transform.transforms[0]),templates,hw)
                role='calibration' if image in scope['calibration'] else 'test'
                scores={a:top1(d) if a=='AD_official' else top1(maps[a]) for a in self.c['arms']}
                record=dict(dataset=ds,class_name=cls,image=image,role=role,scores=scores,template_selected=chosen,template_resized=resized)
                classrows.append(record);rows.append(record)
                if role=='test':
                    tag=key(ds,image);path=self.out/'maps'/f'{tag}.npz'
                    # Exact float64 evaluation maps; W_map aliases official without storing duplicate.
                    np.savez_compressed(path,**{a:maps[a] for a in maps if a!='W_map_top1'})
                    map_index.append(dict(dataset=ds,class_name=cls,image=image,path=str(path.relative_to(self.out)),sha256=sha(path)))
                if ni==19:
                    thresholds[f'{ds}/{cls}']={a:float(np.quantile([r['scores'][a] for r in classrows],.95,method='linear')) for a in self.c['arms']}
                    save(self.out/'thresholds.json',thresholds)
                if ni%20==0:print('PILOT',ds,cls,ni+1,'/',len(scope['test'])+20,'views',self.views,flush=True)
            save(self.out/f'banks_{ds}_{cls}.json',bank_stats)
            save(self.out/'scores.json',rows);save(self.out/'maps.json',map_index)
            del indices,templates
        save(self.out/'assets.json',self.asset_hashes)
        files=['scores.json','thresholds.json','maps.json','assets.json']
        save(self.out/'score_seal.json',dict(status='SEALED_BEFORE_GT_EVALUATION',files={p:sha(self.out/p) for p in files},
             views=self.views,forward_count_is_conservative_upper=bool(self.amendment),resumed_feature_count=self.resume_features,cache_hits=self.reused,elapsed_seconds=time.monotonic()-self.start,workflow_deadline_unix=time.time()+self.c['budget']['wall_seconds']-(time.monotonic()-self.start),gpu_peak_bytes=torch.cuda.max_memory_allocated(),training_updates=0))

    def finish(self,status,error=None):
        save(self.out/'run_receipt.json',dict(status=status,phase=self.phase,error=error,encoder_views=self.views,cache_hits=self.reused,
             elapsed_seconds=time.monotonic()-self.start,gpu_peak_bytes=torch.cuda.max_memory_allocated(),host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--amendment',type=Path);args=p.parse_args()
    run=Run(args.output,args.amendment)
    try:
        if run.amendment:run.local_gpu_qualification()
        else:run.official_qualification();run.cache_qualification()
        run.pilot();run.finish('SCORES_SEALED')
    except Exception:
        error=traceback.format_exc();run.finish('STOPPED',error);raise


if __name__=='__main__':main()
