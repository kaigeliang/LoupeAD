"""Bounded coordinate-repair export; reuse normal banks and exact old queries.

Requires a new explicit GPU authorization. CPU matching/evaluation use the
unchanged frozen tools after this exporter seals a compatible receipt.
"""
import argparse,collections,json,shutil,time
from pathlib import Path
import numpy as np
import prepare_latent_probe as prep
import latent_probe_core as core

def encode(root,normal,old,stage,execution,out,authorized):
    e=prep.read(execution);p=prep.read(stage/'protocol.json');req=prep.read(stage/'request.json.gz')
    if not authorized or e.get('authorized') is not True:raise PermissionError('New explicit coordinate-repair GPU authorization required')
    assert e['exporter_sha256']==prep.sha(__file__) and e['protocol_sha256']==prep.sha(stage/'protocol.json')
    pre=stage/'preflight/receipt.json';pr=prep.read(pre);assert e['preflight_receipt_sha256']==prep.sha(pre) and pr['protocol_sha256']==prep.sha(stage/'protocol.json') and pr['status']=='PASS_CPU_SAMPLING_AND_REENCODING_PREFLIGHT'
    assert prep.sha(stage/'request.json.gz')==p['request_sha256'] and prep.sha(Path(core.__file__))==p['source_sha256']['latent_probe_core.py']
    assert prep.sha(old/'receipt.json')==p['old_encoding_receipt_sha256'];oldrec=prep.read(old/'receipt.json')
    for n in ('references.json','query_vectors.npy'):assert prep.sha(old/n)==oldrec['artifacts'][n]
    oldrefs=prep.read(old/'references.json');assert set(oldrefs)=={r['image'] for r in req['references']}
    refs={};reference_hashes={}
    for name,meta in oldrefs.items():
        path=(old/meta['path']).resolve();assert prep.sha(path)==meta['sha256'];refs[name]={**meta,'path':str(path)};reference_hashes[str(path)]=meta['sha256']
    prior=np.load(old/'query_vectors.npy',allow_pickle=False);assert prior.shape==(11520,384)
    assert prep.sha(root/'geometry.py')==p['geometry_sha256'] and prep.sha(root/'assets/weights/dinov2_vits14_pretrain.pth')==p['weight_sha256']
    assert prep.sha(root/'source_inventory.json')==p['source_inventory_sha256']
    for n,h in prep.read(root/'source_inventory.json')['dinov2_source_sha256'].items():assert prep.sha(root/'assets/third_party/dinov2'/n)==h
    hp=Path(__file__).parent/'export_crop_features.py';assert prep.sha(hp)==p['source_sha256']['export_crop_features.py'];helper=prep.module('repair_helper',hp);geometry=prep.module('repair_geometry',root/'geometry.py')
    r=e['resources'];assert r['max_allocated_bytes']<=p['resources']['GPU_max_allocated_bytes'] and r['cpu_threads']==2 and 1<=r['batch_size']<=4 and 0<r['max_memory_fraction']<=.45 and r['min_free_gpu_memory_mib']>=8192 and r['allow_shared_gpu']==e['allow_shared_gpu']
    assert not out.exists() and shutil.disk_usage(out.parent).free>=p['resources']['minimum_free_disk_bytes'];out.mkdir();(out/'execution.json').write_bytes(execution.read_bytes());started=time.monotonic();encoder=None
    def pixels(row):assert prep.sha(root/'assets/rgb'/row['image'])==row['RGB_sha256']
    try:
        with helper.task_lock(prep.sha(stage/'protocol.json')),helper.time_limit(p['resources']['GPU_wall_limit_seconds']):
            encoder=helper.Encoder({'resources':r,'required_runtime_versions':e['runtime']},root,e['allow_shared_gpu']);parity=[]
            for row in req['parity']:
                pixels(row);_,views,_,_=geometry.load_views(root,row['image'],'clean');assert helper.view_hashes(views)==row['view_sha256'];path=normal/row['old_H']['path'];assert prep.sha(path)==row['old_H']['sha256']
                expected=np.load(path,allow_pickle=False)[row['encode_tiles']];actual=encoder.encode([views[t] for t in row['encode_tiles']]).reshape(-1,32,32,384);error=float(np.max(np.abs(expected-actual)));assert error<=2e-5
                parity.append(dict(image=row['image'],tiles=row['encode_tiles'],max_abs_error=error))
            prep.save(out/'parity.json',dict(status='PASS_SELECTED_BATCH_PARITY',rows=parity,views=24,atol=2e-5,rtol=0));prep.save(out/'references.json',refs)
            q=np.full((11520,384),np.nan,np.float32);by=collections.defaultdict(list);reused=0
            for i,row in enumerate(req['queries']):
                if row['reuse_query_index'] is not None:q[i]=prior[row['reuse_query_index']];reused+=1
                else:by[row['image'],row['condition']].append((i,row))
            for number,row in enumerate(req['test']):
                pixels(row);_,views,_,_=geometry.load_views(root,row['image'],row['condition']);selected=[views[t] for t in row['tiles']]
                for t,v in zip(row['tiles'],selected):assert helper.view_hashes([v])[0]==row['view_sha256'][str(t)]
                a=encoder.encode(selected).reshape(-1,32,32,384);grids=dict(zip(row['tiles'],a))
                for i,query in by[row['image'],row['condition']]:q[i]=core.sample(grids[query['tile']],query['token_xy'])
                if (number+1)%640==0:print(json.dumps(dict(stage='corrected_query_vectors',image_conditions=number+1,elapsed=time.monotonic()-started)),flush=True)
            assert np.isfinite(q).all() and reused==req['budget']['reused_query_rows'] and encoder.views==req['budget']['total_encoder_views'];np.save(out/'query_vectors.npy',q,allow_pickle=False)
            artifacts={str(f.relative_to(out)):prep.sha(f) for f in out.iterdir()};artifacts.update(reference_hashes)
            prep.save(out/'receipt.json',dict(status='SEALED_SELECTED_LATENT_ENCODING',source_sha256=prep.sha(__file__),protocol_sha256=prep.sha(stage/'protocol.json'),execution_sha256=prep.sha(execution),preflight_receipt_sha256=prep.sha(pre),request_sha256=prep.sha(stage/'request.json.gz'),query_rows=11520,reference_images=71,reused_reference_images=71,reused_query_rows=reused,encoder_views=encoder.views,old_encoding_receipt_sha256=prep.sha(old/'receipt.json'),runtime=encoder.versions,GPU_snapshot=encoder.snapshot,peak_GPU_allocated_bytes=encoder.torch.cuda.max_memory_allocated(),wall_seconds=time.monotonic()-started,lineage='Coordinate-only repair: true HF peak q vectors,71 exact normal banks reused. No GT-selected point or added probe arm.',artifacts=artifacts))
    except BaseException as exc:
        prep.save(out/'failure.json',dict(status='FAILED_NO_AUTOMATIC_RETRY',error=repr(exc),encoder_views=0 if encoder is None else encoder.views,elapsed=time.monotonic()-started));raise

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('root','normal-root','old-encoded','stage','execution','output'):a.add_argument('--'+n,type=Path,required=True)
    a.add_argument('--authorize-gpu',action='store_true');v=a.parse_args();encode(v.root,v.normal_root,v.old_encoded,v.stage,v.execution,v.output,v.authorize_gpu)
