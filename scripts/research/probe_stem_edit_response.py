"""Read historical RGB interventions, measure linear stem response on CPU.

Usage: python probe_stem_edit_response.py PROTOCOL GEOMETRY WEIGHTS OUTPUT
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch

start=time.monotonic();protocol,geometry,weights,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads(protocol.read_text());g=json.loads(geometry.read_text())
assert sha(geometry)==p['geometry_sha256'] and sha(weights)==p['weight_sha256']
torch.set_num_threads(1)
w=torch.load(weights,map_location='cpu',weights_only=True)['patch_embed.proj.weight'].numpy().astype(np.float64).reshape(384,588)
_,s,v=np.linalg.svd(w,full_matrices=False);assert (s>s[0]*1e-6).sum()==384
std=np.array([.229,.224,.225]).reshape(3,1,1);rows=[];unavailable=[]
for case in g['cases']:
    geo=case['geometry']
    if not geo['selected_sites']:
        unavailable.append(case['key']);continue
    path=Path(case['npz_path']);assert sha(path)==case['npz_sha256']
    with np.load(path,allow_pickle=False) as z:rgb=z['rgb448'].astype(np.float64)
    y0,x0,y1,x1=geo['patch_yx_yx'];d=np.array(geo['D_coordinates_yx'])
    for index,site in enumerate(geo['selected_sites']):
        n=np.array(site['coordinates_yx']);assert np.all(n-d==n[0]-d[0])
        delta=(rgb[n[:,0],n[:,1]]-rgb[d[:,0],d[:,1]])
        responses={}
        for name,coords,values in [('D',d,delta),('N',n,-delta)]:
            patch=np.zeros((14,14,3));patch[coords[:,0]-y0,coords[:,1]-x0]=values
            flat=(patch.transpose(2,0,1)/255/std).reshape(-1)
            projected=w@flat;row=v.T@(v@flat);null=flat-row
            energy=float(flat@flat);output=float(projected@projected)
            scalar=np.array([sum(w[j,k]*flat[k] for k in range(588)) for j in range(384)])
            assert np.max(np.abs(scalar-projected))<1e-12
            assert abs(float(row@row+null@null)-energy)<1e-10*max(1,energy)
            responses[name]=dict(input_energy=energy,output_energy=output,
                gain=output/energy if energy>1e-12 else None,
                null_fraction=float(null@null)/energy if energy>1e-12 else None)
        assert abs(responses['D']['input_energy']-responses['N']['input_energy'])<1e-12
        valid=min(responses['D']['input_energy'],responses['N']['output_energy'])>1e-12
        ratio=responses['D']['output_energy']/responses['N']['output_energy'] if valid else None
        rows.append(dict(key=case['key'],image=case['image'],site=index+1,D=responses['D'],N=responses['N'],ratio=ratio))
assert len(rows)==8 and len(unavailable)==4 and time.monotonic()-start<120
passed=all(x['ratio'] is not None and x['ratio']<=.9 for x in rows)
result=dict(status='NECESSARY_PATTERN_PRESENT_NOT_METHOD_GO' if passed else 'NECESSARY_PATTERN_NOT_ESTABLISHED',
    rows=rows,unavailable=unavailable,seconds=time.monotonic()-start,
    protocol_sha256=sha(protocol),geometry_sha256=sha(geometry),weight_sha256=sha(weights),script_sha256=sha(Path(__file__)),
    scalar_product_crosscheck='PASS',energy_decomposition='PASS',boundary=p['boundary'],gpu=False,encoder_forwards=0)
with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(result,indent=2))
