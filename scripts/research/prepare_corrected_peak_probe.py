"""Prepare a coordinate-only repair of the frozen latent qualification.

Does not alter its scientific arms, splits, learner or gates. References and
exact query-vector matches are reused; only missing true-peak tiles are requested.
"""
import argparse,collections
from pathlib import Path
from prepare_latent_probe import read,sha,save,gzwrite
from latent_probe_core import locate
from audit_peak_coordinate_contract import actual_peak_xy
import gzip,json

def prepare(repo,bundle,out):
    assert not out.exists();old=repo/'research/outputs/latent_information_probe_v1';p=read(old/'execution/protocol.json');req=read(old/'execution/request.json.gz')
    assert sha(bundle)==p['old_bundle_sha256']['test'];t={(r['image_id'],r['condition']):r for r in read(bundle)['images']}
    with gzip.open(repo/'research/outputs/multiscale_region_v1/prediction/predictions.jsonl.gz','rt') as f:pred={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in map(json.loads,f)}
    reuse={(r['image'],r['condition'],r['tile'],*r['token_xy']):i for i,r in enumerate(req['queries'])};needed=collections.defaultdict(set);queries=[]
    for r in req['queries']:
        xy=actual_peak_xy(pred[r['class_name'],r['seed'],r['condition'],r['image']]);e=t[r['image'],r['condition']];loc=locate(xy,e['native_wh'],e['boxes_native_half_open']);i=reuse.get((r['image'],r['condition'],loc['tile'],*loc['token_xy']))
        queries.append(dict(class_name=r['class_name'],seed=r['seed'],condition=r['condition'],image=r['image'],peak_xy=xy,**loc,reuse_query_index=i))
        if i is None:needed[r['image'],r['condition']].add(loc['tile'])
    tests=[]
    for (image,condition),tiles in sorted(needed.items()):
        e=t[image,condition];tests.append(dict(image=image,condition=condition,class_name=e['class_name'],tiles=sorted(tiles),native_wh=e['native_wh'],boxes_native=e['boxes_native_half_open'],RGB_sha256=e['source_image_file_sha256'],view_sha256={str(i):e['view_payload_sha256'][i] for i in tiles}))
    budget=dict(test_images=960,test_conditions=len(tests),query_rows=11520,unique_test_views=sum(len(r['tiles']) for r in tests),reference_images=71,reference_views=0,reused_reference_images=71,parity_views=24,reused_query_rows=sum(r['reuse_query_index'] is not None for r in queries),query_vector_bytes=11520*384*4,reference_npy_bytes=0,temporary_full_test_feature_cache_bytes=0)
    budget['total_encoder_views']=budget['unique_test_views']+24;assert budget['unique_test_views']==4899 and budget['total_encoder_views']==4923
    req.update(queries=queries,test=tests,budget=budget);out.mkdir(parents=True);gzwrite(out/'request.json.gz',req)
    p.update(version='DIRECTION_VS_SCALAR_CORRECTED_COORDINATES_V1',state='COORDINATE_REPAIR_CPU_PREPARED_GPU_NOT_AUTHORIZED',request_sha256=sha(out/'request.json.gz'),budget=budget,
        repair_generator_sha256=sha(__file__),coordinate_adapter_sha256=sha(Path(__file__).parent/'audit_peak_coordinate_contract.py'),old_protocol_sha256=sha(old/'execution/protocol.json'),old_encoding_receipt_sha256=sha(old/'encoding/receipt.json'),old_invalidation_sha256=sha(old/'INVALIDATED.json'),
        repair='Interpret source boxes as y0,x0,y1,x1 and pass x0,y0 to native geometry. Scientific arms/splits/learner/gates unchanged. No GT-selected points in this repair.',
        selected_export='Reuse hash-authenticated old71 normal reference arrays and exact query vector matches. Reencode only4899 missing true-peak test views plus24 normal parity. Store all11520 repaired query vectors. No GT anchors or new fitting arms.',
        peak='TRUE frozen HF global maximum: explicit [box[1],box[0]] conversion from source yx boxes. All images included, no GT/error-selected peaks.')
    save(out/'protocol.json',p);print(json.dumps(budget))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','bundle','output'):a.add_argument('--'+n,type=Path,required=True)
    v=a.parse_args();prepare(v.repo,v.bundle,v.output)
