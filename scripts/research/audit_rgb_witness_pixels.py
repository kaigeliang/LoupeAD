"""Bounded CPU pixel replay and direct exhaustive registration audit (no GT).

Select first saved normal/test query per class, all five distinct witnesses.
Exhaustive 225-position direct oracle uses the first witness at both resolutions.
"""
import argparse,gzip,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
from PIL import Image
import rgb_witness_core as core

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def direct(q,n):
    width=len(q);start=3*width//8;end=start+width//4
    keep=np.ones(q.shape[:2],bool);keep[start:end,start:end]=False
    a=q[keep];b=n[keep];am=a.mean(0);bm=b.mean(0)
    gain=np.clip(((a-am)*(b-bm)).sum(0)/np.maximum(((b-bm)**2).sum(0),len(a)*1e-8),.5,2)
    bias=am-gain*bm;scale=max(float(np.std(a,axis=0).dot(np.std(a,axis=0))/3)**.5,.05)
    residual=(q-(n*gain+bias))/scale
    c=float(np.sqrt(np.mean(residual[keep]**2)))
    v=np.sqrt(np.mean(residual[~keep]**2,axis=1));count=20*(width//56)**2
    return c,float(np.partition(v,len(v)-count)[-count:].mean()),gain,bias

def main(root,parent,stage,out):
    assert not out.exists();receipt=read(stage/'evidence/receipt.json')
    for n,h in receipt['artifacts'].items():assert sha(stage/'evidence'/n)==h
    assert sha(core.__file__)==receipt['source_sha256']['rgb_witness_core.py']
    spec=importlib.util.spec_from_file_location('geometry',root/'geometry.py');geo=importlib.util.module_from_spec(spec);spec.loader.exec_module(geo)
    cache={}
    def views(name,condition):
        k=(name,condition)
        if k not in cache:
            p=root/'assets/rgb'/name;assert sha(p)==receipt['verified_rgb_sha256'][name]
            with Image.open(p) as im:a=np.asarray(im.convert('RGB'))
            im=Image.fromarray(geo.stress_rgb(a,condition))
            cache[k]={f:np.asarray(im.resize((448*f,448*f),Image.Resampling.BILINEAR)) for f in (1,2)}
        return cache[k]
    details=[];maximum=0.;different=0;largest_excess=0.;comparisons=0;distinct=0
    for p in sorted((stage/'evidence').glob('*.jsonl.gz')):
        with gzip.open(p,'rt') as f:r=json.loads(next(f))
        assert len({w['image'] for w in r['witnesses']})==5
        if r['role']=='normal_fit':assert r['image'] not in {w['image'] for w in r['witnesses']}
        distinct+=1;qrgb=views(r['image'],r['condition']);cls=r['class_name']
        with np.load(parent/'output/galleries'/(cls+'.npz')) as data:permutation=data['permutation']
        for wi,w in enumerate(r['witnesses']):
            normal=views(w['image'],'clean')
            for factor,family,offset_name in [(1,'LO_ALIGN','lo_offset'),(2,'HI_ALIGN','hi_offset')]:
                xy=tuple(factor*v for v in w['xy']);q=core.crop(qrgb[factor],tuple(factor*v for v in r['peak_xy']),56*factor)
                dx,dy=w[offset_name];n=core.crop(normal[factor],(xy[0]+dx,xy[1]+dy),56*factor)
                c,z,g,b=direct(q,n);err=max(abs(c-r['evidence'][family][wi][0]),abs(z-r['evidence'][family][wi][1]));maximum=max(maximum,err);comparisons+=2
                if factor==2:
                    fixed=direct(q,core.crop(normal[2],xy,112))
                    maximum=max(maximum,*[abs(fixed[j]-r['evidence']['HI_FIXED'][wi][j]) for j in (0,1)]);comparisons+=2
                    cell=((w['xy'][1]-7)//14)*32+(w['xy'][0]-7)//14;s=int(permutation[cell]);sx,sy=2*(7+14*(s%32))+dx,2*(7+14*(s//32))+dy
                    sn=core.crop(normal[2],(sx,sy),112);keep=core.mask(112);a=q[keep];scale=max(float(np.sqrt(np.mean((a-a.mean(0))**2))),.05)
                    pixel=np.sqrt(np.mean(((q-(g*sn+b))/scale)[~keep]**2,axis=1));sz=float(np.partition(pixel,len(pixel)-80)[-80:].mean())
                    maximum=max(maximum,abs(sz-r['evidence']['HI_SHUFFLE'][wi][1]),abs(c-r['evidence']['HI_SHUFFLE'][wi][0]));comparisons+=2
                if wi==0:
                    search=core.crop(normal[factor],xy,56*factor,7*factor);oracle=[]
                    for y in range(0,14*factor+1,factor):
                        for x in range(0,14*factor+1,factor):oracle.append((direct(q,search[y:y+56*factor,x:x+56*factor])[0],x-7*factor,y-7*factor))
                    best=min(oracle);excess=c-best[0];largest_excess=max(largest_excess,excess);same=[best[1],best[2]]==[dx,dy];different+=not same
                    details.append(dict(class_name=cls,role=r['role'],image=r['image'],factor=factor,chosen_offset=[dx,dy],direct_offset=list(best[1:]),same_offset=same,context_excess=excess))
        cache.clear()
    assert maximum<1e-10,maximum
    assert largest_excess<1e-4,largest_excess
    result=dict(status='PASS_BOUNDED_PIXEL_AUDIT',source_sha256=sha(__file__),evidence_receipt_sha256=sha(stage/'evidence/receipt.json'),
        queries=distinct,replayed_scalar_values=comparisons,maximum_replay_error=maximum,direct_search_cases=len(details),direct_positions_per_case=225,
        different_minimum_offsets=different,maximum_context_excess=largest_excess,details=details,GT_read=False,GPU_calls=0,
        limitations='Same-author separate direct formula; bounded sampling, not independent personnel review or exhaustive audit of all pixels.')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='details'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','parent','stage','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();main(a.root,a.parent,a.stage,a.output)
