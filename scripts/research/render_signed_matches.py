"""Render frozen nearest-reference identities, not a detector. RUN_ROOT PROJECT OUT."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw
root,project,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=read(root/'feature_readout_probe_protocol.json');refs=read(root/'residual_vector_reference_qualification.json')
manifest_path=project/'research/course/visa12_v1/manifest.json'
assert sha(manifest_path)==p['manifest_sha256']
samples={r['image']:r for r in read(manifest_path)['samples']}
qroot=root/'feature_readout_probe_20261102';mroot=root/'signed_residual_transfer_accurate_dot_20261102'
qfiles={r['image']:r for r in read(qroot/'receipt.json')['records']};mfiles={r['image']:r for r in read(mroot/'receipt.json')['records']}
raw=project/'data/visa12/raw';records=[];counts=[]
def arrays(r):
    qp=qroot/qfiles[r['image']]['file'];mp=mroot/mfiles[r['image']]['file']
    assert sha(qp)==qfiles[r['image']]['sha256'] and sha(mp)==mfiles[r['image']]['sha256']
    with np.load(qp) as z:g=z['gt_fraction'].ravel().copy()
    with np.load(mp) as z:d=z['distance'].copy();idx=z['index'].copy()
    return g,d,idx
def rgb(path):
    assert sha(raw/path)==samples[path]['image_audit']['sha256']
    return np.asarray(Image.open(raw/path).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).copy()
def boxed(im,token,gt=None):
    a=Image.fromarray(im);draw=ImageDraw.Draw(a)
    if gt is not None:
        contours,_=cv2.findContours(gt.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            points=[tuple(map(int,z)) for z in c[:,0,:]]
            if len(points)>1:draw.line(points+[points[0]],fill=(0,255,0),width=1)
    y,x=divmod(token,32);draw.rectangle((x*14,y*14,x*14+13,y*14+13),outline='red',width=2)
    return a
def crop(im,token):
    y,x=divmod(token,32);cx=x*14+7;cy=y*14+7
    a=boxed(im,token).crop((cx-42,cy-42,cx+42,cy+42))
    return a.resize((448,448),Image.Resampling.NEAREST)
for cat in sorted({r['category'] for r in p['cases']}):
    abnormal=[];normal=[]
    for r in p['cases']:
        if r['category']!=cat or (r['label'] and not r['persistent_miss']):continue
        g,d,idx=arrays(r)
        if r['label']:
            rounded=np.round(np.clip(g,0,1),5);token=int(rounded.argmax())
            abnormal.append((float(rounded[token]),r['image'],token,r))
        else:normal.append((float(d.max()),r['image'],int(d.argmax()),r))
    abnormal.sort(key=lambda x:(-x[0],x[1]));normal.sort(key=lambda x:(-x[0],x[1]))
    counts.append(dict(category=cat,persistent=len(abnormal),half_covered=sum(a[0]>=.5 for a in abnormal)))
    panel=Image.new('RGB',(1792,944),'white');draw=ImageDraw.Draw(panel)
    for row,selected in enumerate([abnormal[0],normal[0]]):
        _,image,token,r=selected;g,d,idx=arrays(r);bank_index=int(idx[token]);view,rt=divmod(bank_index,1024)
        ref=[x for x in refs['records'] if x['category']==cat][view]
        qi=rgb(image);ri=rgb(ref['image']);angle=ref['angle']
        if angle:
            mat=cv2.getRotationMatrix2D((224.,224.),angle,1.)
            ri=cv2.warpAffine(ri,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT)
        gt=None
        if r['mask']:
            assert sha(raw/r['mask'])==r['mask_sha256']
            gt=np.asarray(Image.open(raw/r['mask']).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
        y=row*472
        for col,im in enumerate([boxed(qi,token,gt),boxed(ri,rt),crop(qi,token),crop(ri,rt)]):panel.paste(im,(448*col,y+24))
        draw.text((4,y+4),f'{image} token={token} GTfrac={float(g[token]):.4f}',fill='black')
        draw.text((452,y+4),f'{ref["image"]} angle={angle} token={rt}',fill='black')
        draw.text((900,y+4),f'query crop84; cosine distance={float(d[token]):.5f}',fill='black')
        draw.text((1348,y+4),'reference crop84; red=14px token',fill='black')
        records.append(dict(category=cat,image=image,label=r['label'],query_token=token,gt_fraction=float(g[token]),distance=float(d[token]),reference=ref['image'],angle=angle,reference_token=rt,bank_index=bank_index,image_sha256=samples[image]['image_audit']['sha256'],reference_sha256=samples[ref['image']]['image_audit']['sha256']))
    panel.save(out/(cat+'.png'))
result=dict(status='RENDERED_NOT_VISUALLY_REVIEWED',records=records,counts=counts,script_sha256=sha(Path(__file__)),selection='One persistent FN per class: largest GT token coverage rounded5decimals clipped[0,1], path ties; normal: largest raw cosine token distance over all normals, path ties.',limits=['GT diagnostic selection, not population estimate.','Patch rectangle is embedding location, not exclusive ViT receptive field.','Normal maximum may be background; no semantic correspondence guaranteed.','84px crops use black padding outside canvas; full images shown alongside.'])
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(counts),flush=True)
