"""Explicitly authorized sparse-view encoding, followed by separate CPU matching.

encode refuses to load torch without both an authorized execution file and the
--authorize-gpu switch. match is CPU-only. All outputs must be new directories.
"""
import argparse,collections,hashlib,json,os,resource,shutil,sys,time
from pathlib import Path
import numpy as np
import prepare_latent_probe as prep
import latent_probe_core as core

def encode(root,normal_root,stage,preflight,execution,out,authorized):
    e=prep.read(execution);p=prep.read(stage/'protocol.json');req=prep.read(stage/'request.json.gz');pr=prep.read(preflight/'receipt.json')
    if not authorized or e.get('authorized') is not True:raise PermissionError('Explicit new GPU authorization required before encoder construction')
    r=e['resources'];limits=p['resources']
    assert r['max_allocated_bytes']<=limits['GPU_max_allocated_bytes'] and r['cpu_threads']==limits['CPU_threads']
    assert 0<r['max_memory_fraction']<=.45 and 1<=r['batch_size']<=4 and r['min_free_gpu_memory_mib']>=8192
    assert r['allow_shared_gpu']==e['allow_shared_gpu']
    assert e['exporter_sha256']==prep.sha(__file__) and e['protocol_sha256']==prep.sha(stage/'protocol.json')
    assert e['preflight_receipt_sha256']==prep.sha(preflight/'receipt.json') and pr['protocol_sha256']==prep.sha(stage/'protocol.json')
    assert prep.sha(stage/'request.json.gz')==p['request_sha256'] and pr['status']=='PASS_CPU_SAMPLING_AND_REENCODING_PREFLIGHT'
    assert prep.sha(Path(core.__file__))==p['source_sha256']['latent_probe_core.py']
    assert prep.sha(root/'geometry.py')==p['geometry_sha256'] and prep.sha(root/'assets/weights/dinov2_vits14_pretrain.pth')==p['weight_sha256']
    assert prep.sha(root/'source_inventory.json')==p['source_inventory_sha256']
    for n,h in prep.read(root/'source_inventory.json')['dinov2_source_sha256'].items():assert prep.sha(root/'assets/third_party/dinov2'/n)==h
    helper_path=Path(__file__).parent/'export_crop_features.py';assert prep.sha(helper_path)==p['source_sha256']['export_crop_features.py'];helper=prep.module('latent_encode_helper',helper_path)
    geometry=prep.module('latent_encode_geometry',root/'geometry.py');assert not out.exists() and out.parent.is_dir()
    assert shutil.disk_usage(out.parent).free>=p['resources']['minimum_free_disk_bytes'];out.mkdir()
    (out/'execution.json').write_bytes(Path(execution).read_bytes());started=time.monotonic();encoder=None
    def verify_rgb(r):assert prep.sha(root/'assets/rgb'/r['image'])==r['RGB_sha256']
    try:
        with helper.task_lock(prep.sha(stage/'protocol.json')),helper.time_limit(p['resources']['GPU_wall_limit_seconds']):
            encoder=helper.Encoder({'resources':e['resources'],'required_runtime_versions':e['runtime']},root,e.get('allow_shared_gpu',False))
            parity=[]
            for r in req['parity']:
                verify_rgb(r);_,views,_,_=geometry.load_views(root,r['image'],'clean');assert helper.view_hashes(views)==r['view_sha256']
                old=normal_root/r['old_H']['path'];assert prep.sha(old)==r['old_H']['sha256'];expected=np.load(old,allow_pickle=False)[r['encode_tiles']]
                observed=encoder.encode([views[t] for t in r['encode_tiles']]).reshape(-1,32,32,384)
                error=float(np.max(np.abs(expected-observed)));parity.append(dict(image=r['image'],tiles=r['encode_tiles'],max_abs_error=error));assert error<=2e-5,'NORMAL_PARITY_FAILED_NO_REFERENCE_OR_TEST_ENCODING'
            prep.save(out/'parity.json',dict(status='PASS_SELECTED_BATCH_PARITY',images=12,views=24,atol=2e-5,rtol=0,rows=parity))
            refs={}
            for r in req['references']:
                verify_rgb(r);_,views,_=helper.branch_views(geometry,root,r['image'],True);assert helper.view_hashes(views['H'])==r['view_sha256']
                a=encoder.encode(views['H']).reshape(8,4,32,32,384);name='references/'+hashlib.sha256(r['image'].encode()).hexdigest()+'.npy'
                refs[r['image']]=helper.save_array(out,name,a,(8,4,32,32,384))
            prep.save(out/'references.json',refs);print(json.dumps(dict(stage='reference_export_complete',images=len(refs),elapsed=time.monotonic()-started)),flush=True)
            by=collections.defaultdict(list)
            for i,r in enumerate(req['queries']):by[r['image'],r['condition']].append((i,r))
            q=np.full((11520,384),np.nan,dtype='float32')
            for number,r in enumerate(req['test']):
                verify_rgb(r);_,views,_,_=geometry.load_views(root,r['image'],r['condition'])
                selected=[views[t] for t in r['tiles']]
                for tile,view in zip(r['tiles'],selected):assert helper.view_hashes([view])[0]==r['view_sha256'][str(tile)]
                a=encoder.encode(selected).reshape(-1,32,32,384);features=dict(zip(r['tiles'],a))
                for i,row in by[r['image'],r['condition']]:q[i]=core.sample(features[row['tile']],row['token_xy'])
                if (number+1)%640==0:print(json.dumps(dict(stage='test_selected_vectors',image_conditions=number+1,elapsed=time.monotonic()-started)),flush=True)
            assert np.isfinite(q).all() and encoder.views==req['budget']['total_encoder_views'];np.save(out/'query_vectors.npy',q,allow_pickle=False)
            prep.save(out/'receipt.json',dict(status='SEALED_SELECTED_LATENT_ENCODING',source_sha256=prep.sha(__file__),protocol_sha256=prep.sha(stage/'protocol.json'),execution_sha256=prep.sha(execution),
                preflight_receipt_sha256=prep.sha(preflight/'receipt.json'),request_sha256=prep.sha(stage/'request.json.gz'),query_rows=11520,reference_images=71,encoder_views=encoder.views,
                runtime=encoder.versions,GPU_snapshot=encoder.snapshot,peak_GPU_allocated_bytes=encoder.torch.cuda.max_memory_allocated(),wall_seconds=time.monotonic()-started,
                lineage='New authorized encoding; selected old pixel views authenticated and normal parity checked. Not recovered old test/reference array bytes.',
                artifacts={str(f.relative_to(out)):prep.sha(f) for f in sorted(out.rglob('*')) if f.is_file()}))
    except BaseException as exc:
        prep.save(out/'failure.json',dict(status='FAILED_NO_AUTOMATIC_RETRY',error=repr(exc),encoder_views=0 if encoder is None else encoder.views,elapsed=time.monotonic()-started));raise

def match(stage,encoded,out):
    assert not out.exists();p=prep.read(stage/'protocol.json');req=prep.read(stage/'request.json.gz');receipt=prep.read(encoded/'receipt.json');started=time.monotonic()
    assert receipt['status']=='SEALED_SELECTED_LATENT_ENCODING' and receipt['protocol_sha256']==prep.sha(stage/'protocol.json') and receipt['request_sha256']==prep.sha(stage/'request.json.gz')
    assert prep.sha(Path(core.__file__))==p['source_sha256']['latent_probe_core.py']
    for n,h in receipt['artifacts'].items():assert prep.sha(encoded/n)==h,n
    q=np.load(encoded/'query_vectors.npy',allow_pickle=False);refs=prep.read(encoded/'references.json');neighbor=np.full(q.shape,np.nan,dtype='float32');distance=np.full(len(q),np.nan);index=np.full(len(q),-1,dtype='int64');groups=[]
    for cls,seed_ids in sorted(req['reference_ids'].items()):
        for seed,ids in sorted(seed_ids.items()):
            assert time.monotonic()-started<p['resources']['CPU_match_wall_limit_seconds']
            bank=np.concatenate([np.load(encoded/refs[image]['path'],mmap_mode='r').reshape(-1,384) for image in ids]);assert bank.shape==(131072,384)
            rows=np.array([i for i,r in enumerate(req['queries']) if r['class_name']==cls and r['seed']==int(seed)])
            d,j=core.nearest(q[rows],bank);distance[rows]=d;index[rows]=j;neighbor[rows]=bank[j]
            assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<p['resources']['CPU_match_RSS_limit_bytes']
            groups.append(dict(class_name=cls,seed=int(seed),query_rows=len(rows),reference_ids=ids,bank_rows=len(bank)));del bank
            print(json.dumps(dict(stage='CPU_match',class_name=cls,seed=seed,elapsed=time.monotonic()-started)),flush=True)
    assert np.isfinite(neighbor).all() and np.isfinite(distance).all() and (index>=0).all()
    assert np.max(np.abs(np.linalg.norm(q.astype(float)-neighbor.astype(float),axis=1)-distance))<1e-12
    out.mkdir();np.savez_compressed(out/'vectors.npz',query=q,normal=neighbor,distance=distance,bank_index=index);prep.save(out/'groups.json',groups)
    prep.save(out/'receipt.json',dict(status='SEALED_CPU_LATENT_PAIRS',source_sha256=prep.sha(__file__),protocol_sha256=prep.sha(stage/'protocol.json'),encoder_receipt_sha256=prep.sha(encoded/'receipt.json'),
        rows=11520,wall_seconds=time.monotonic()-started,GPU_calls=0,encoder_calls=0,GT_read=False,artifacts={f.name:prep.sha(f) for f in out.iterdir()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True);a=sub.add_parser('encode')
    for name in ('root','normal-root','stage','preflight','execution','output'):a.add_argument('--'+name,type=Path,required=True)
    a.add_argument('--authorize-gpu',action='store_true');a=sub.add_parser('match')
    for name in ('stage','encoded','output'):a.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    if a.mode=='encode':encode(a.root,a.normal_root,a.stage,a.preflight,a.execution,a.output,a.authorize_gpu)
    else:match(a.stage,a.encoded,a.output)
