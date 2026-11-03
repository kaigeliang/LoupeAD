"""Audit raw corner descriptors and render all corners; no score-based selection.

Usage: script RESULT SOURCE_PROTOCOL RAW_DIR NEW_OUTPUT_DIR
Top row: first two lexical normal and anomalous images per class. All corners below.
"""
import sys
import json
import math
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

result, source, raw, out = map(Path,sys.argv[1:])
out.mkdir(exist_ok=False)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
r = json.loads(result.read_text())
assert sha(source)==r['source_sha256']
cases = json.loads(source.read_text())['cases']
saved = dict(zip(r['feature_image_order'],r['features']['pooled_four_corners']))
records,panels = [],[]
max_error = 0.
for cat in sorted({c['category'] for c in cases}):
    cs = sorted([c for c in cases if c['category']==cat],key=lambda c:c['image'])
    chosen = [c['image'] for label in (0,1) for c in [c for c in cs if c['label']==label][:2]]
    panel = Image.new('RGB',(1600,280+88*math.ceil(len(cs)/20)),(240,240,240))
    draw = ImageDraw.Draw(panel)
    for j,c in enumerate(cs):
        path = raw/c['image']; assert sha(path)==c['image_sha256']
        with Image.open(path) as im:
            a = im.convert('RGB').resize((448,448),Image.Resampling.BILINEAR)
        patches = [a.crop((x,y,x+16,y+16)) for y,x in ((0,0),(0,432),(432,0),(432,432))]
        pixels = np.concatenate([np.asarray(z).reshape(-1,3) for z in patches]).astype(np.float64)
        desc = np.r_[*[np.bincount((pixels[:,ch]//16).astype(int),minlength=16)/1024 for ch in range(3)],pixels.sum(0)/(1024*255),np.sqrt(np.maximum((pixels*pixels).mean(0)-pixels.mean(0)**2,0))/255]
        error=float(np.max(np.abs(desc-saved[c['image']])))
        max_error=max(max_error,error);assert error<1e-10
        expanded_overlap=0
        if c['label']:
            mp=raw/c['mask'];assert sha(mp)==c['mask_sha256']
            with Image.open(mp) as im:
                m=np.asarray(im.convert('L'))>0
            h,w=m.shape; bh,bw=math.ceil(20*h/448),math.ceil(20*w/448)
            expanded_overlap=sum(int(m[y:y+bh,x:x+bw].sum()) for y,x in ((0,0),(0,w-bw),(h-bh,0),(h-bh,w-bw)))
        tile=Image.new('RGB',(64,64))
        for k,z in enumerate(patches):
            tile.paste(z.resize((32,32),Image.Resampling.NEAREST),((k%2)*32,(k//2)*32))
        x,y=(j%20)*80,280+(j//20)*88
        panel.paste(tile,(x,y))
        draw.text((x,y+65),('A' if c['label'] else 'N')+Path(c['image']).stem,fill=(150,0,0) if c['label'] else (0,0,0))
        if c['image'] in chosen:
            x=chosen.index(c['image'])*400
            panel.paste(a.resize((224,224)),(x,28))
            panel.paste(tile,(x+230,28))
            draw.text((x,8),cat+' '+('A' if c['label'] else 'N')+Path(c['image']).stem,fill=(0,0,0))
        records.append(dict(image=c['image'],descriptor_max_error=error,expanded_native_corner_gt_pixels=expanded_overlap))
    path=out/(cat+'.png');panel.save(path)
    panels.append(dict(category=cat,file=path.name,sha256=sha(path),full_images=chosen,size=list(panel.size)))
receipt=dict(result_sha256=sha(result),source_sha256=sha(source),script_sha256=sha(__file__),descriptor_images_checked=len(records),max_descriptor_difference=max_error,expanded_native_gt_overlap_images=sum(v['expanded_native_corner_gt_pixels']>0 for v in records),records=records,panels=panels,limits=['Visual content must still be reviewed; zero annotated GT does not prove pure background.','20px native-projected corner check is conservative relative to 16px bilinear crops; not foreground segmentation.'])
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='records'}))
