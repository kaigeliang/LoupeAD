"""CPU diagnostic: PROTOCOL PROJECT REBUILT_MAPS NEW_OUTPUT_DIRECTORY."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw

pp,root,mp,out=map(Path,sys.argv[1:]);p=json.loads(pp.read_text())
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
dp=root/'runs/course_p1p2_visa12_v1/metrics/template_common448/pcb3.json'
manifest=root/'research/course/visa12_v1/manifest.json'
assert sha(dp)==p['template_detail_sha256'] and sha(manifest)==p['manifest_sha256'] and sha(mp)==p['rebuild_maps_sha256']
d=json.loads(dp.read_text());idx={r['image']:r for r in d['predictions']};mi={s['image']:s for s in json.loads(manifest.read_text())['samples']};normal=idx[p['normal_image']]
mask=np.load(mp)[f"m{p['map_index']}"]>p['map_threshold'];assert mask.sum()==226
def warp(r):return np.vstack([np.asarray(r['extra']['warp'],float),[0,0,1]])
assert normal['extra']['ecc_failure'] is None
out.mkdir(parents=True,exist_ok=False);rows=[];selected=[];roundtrip=0.
for r in d['predictions']:
    if r['label']!=1:continue
    path=root/'data/visa12/raw'/r['mask'];assert sha(path)==mi[r['image']]['mask_audit']['sha256']
    gt=np.array(Image.open(path).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
    row=dict(image=r['image'],mask_sha256=sha(path),reference=r['extra']['reference'],same_reference=r['extra']['reference']==normal['extra']['reference'],ecc_failure=r['extra']['ecc_failure'],eligible=False,gt_pixels=int(gt.sum()))
    if row['same_reference'] and r['extra']['ecc_failure'] is None:
        transform=np.linalg.inv(warp(r))@warp(normal)
        error=float(np.max(np.abs(warp(r)@transform-warp(normal))));roundtrip=max(roundtrip,error);assert error<1e-9
        roi=cv2.warpAffine(mask.astype(np.uint8),transform[:2],(448,448),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
        ratio=float(roi.sum()/mask.sum());overlap=int((roi&gt).sum())
        row.update(eligible=ratio>=.95,area_retained=ratio,overlap_pixels=overlap,transform=transform.tolist())
        if row['eligible'] and overlap>0:
            selected.append((r,roi,gt))
    rows.append(row)
assert len(rows)==100
panels=[]
for page in range((len(selected)+3)//4):
    panel=Image.new('RGB',(896,480*min(4,len(selected)-4*page)),'white');draw=ImageDraw.Draw(panel)
    for j,(r,roi,gt) in enumerate(selected[4*page:4*page+4]):
        path=root/'data/visa12/raw'/r['image'];assert sha(path)==mi[r['image']]['image_audit']['sha256']
        im=Image.open(path).convert('RGB').resize((448,448),Image.Resampling.BILINEAR);arr=np.array(im);overlay=arr.copy();overlay[gt]=((overlay[gt].astype(float)+[255,0,0])/2).astype(np.uint8);overlay[roi]=[255,255,0]
        panel.paste(im,(0,j*480+24));panel.paste(Image.fromarray(overlay),(448,j*480+24));draw.text((4,j*480+4),r['image']+' GT red; transported normal alarm yellow',fill='black')
    file=out/f'page{page}.png';panel.save(file);panels.append({'file':file.name,'sha256':sha(file)})
result=dict(status='GT_ONLY_SPATIAL_QUALIFICATION',normal_reference=normal['extra']['reference'],rows=rows,same_reference=sum(x['same_reference'] for x in rows),eligible=sum(x['eligible'] for x in rows),selected=[r['image'] for r,_,_ in selected],roundtrip_max_error=roundtrip,panels=panels,protocol_sha256=sha(pp),script_sha256=sha(__file__))
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print({k:result[k] for k in ['normal_reference','same_reference','eligible','selected','roundtrip_max_error']})
