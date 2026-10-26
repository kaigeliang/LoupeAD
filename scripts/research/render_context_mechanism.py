"""Render score-hidden correspondence sheets, then optionally reveal center/GT.

Raw data stay outside Git. Candidate ordering is fixed by SHA, not score.
"""
import argparse
import functools
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ap=argparse.ArgumentParser()
ap.add_argument('--root',required=True,type=Path)
ap.add_argument('--reveal',action='store_true')
a=ap.parse_args();P=a.root
result=json.loads((P/'result/matches.json').read_text())
points=json.loads((P/'result/points.json').read_text())
selection=json.loads((P/'selection.json').read_text())
meta={r['image_id']:r for r in selection['donors']+selection['query']['Normal']+selection['query']['Anomaly']}
fontpath='/System/Library/Fonts/Supplemental/Arial.ttf'
font=ImageFont.truetype(fontpath,18);big=ImageFont.truetype(fontpath,24)

@functools.lru_cache(maxsize=70)
def views(image):
    row=meta[image];p=P/'raw'/image
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['source_image_file_sha256']
    im=Image.open(p).convert('RGB');w,h=im.size;cw,ch=round(4*w/7),round(4*h/7)
    boxes=row.get('boxes_native_half_open',[(x,y,x+cw,y+ch) for y in (0,h-ch) for x in (0,w-cw)])
    return [im.crop(b).resize((448,448),Image.Resampling.BILINEAR) for b in boxes]

def panel(image,cell):
    t,r,c=cell;v=views(image)[t].copy();d=ImageDraw.Draw(v)
    d.rectangle(((c-2)*14,(r-2)*14,(c+3)*14-1,(r+3)*14-1),outline='#00bcd4',width=2)
    if not a.reveal:d.rectangle(((c-1)*14,(r-1)*14,(c+2)*14-1,(r+2)*14-1),fill='#8a8a8a')
    else:d.rectangle((c*14,r*14,(c+1)*14-1,(r+1)*14-1),outline='#ff00bd',width=2)
    zoom=v.crop(((c-4)*14,(r-4)*14,(c+5)*14,(r+5)*14)).resize((252,252),Image.Resampling.NEAREST)
    return v.resize((252,252)),zoom

order=sorted(range(len(points)),key=lambda i:hashlib.sha256(('blind-case|'+points[i]['point_id']).encode()).hexdigest())
key=[];directory=P/('revealed' if a.reveal else 'blinded');directory.mkdir(exist_ok=True)
if a.reveal:assert (P/'visual_annotations.json').is_file(), 'Seal annotations before reveal'
for idx,i in enumerate(order,1):
    point=points[i];opaque=f'X{idx:02d}';candidates=[]
    for arm in ['ContextNormal','CenterNormal']:
        for rank,d in enumerate(result['results'][arm]['donors'][i]):
            candidates.append(dict(arm=arm,rank=rank,donor=d))
    candidates.sort(key=lambda d:hashlib.sha256((opaque+'|'+d['arm']+'|'+str(d['rank'])).encode()).hexdigest())
    sheet=Image.new('RGB',(1420,660),'#f4f6f9');draw=ImageDraw.Draw(sheet)
    title=opaque+'  '+('REVEALED '+point['point_id']+' '+Path(point['image_id']).name if a.reveal else 'STRUCTURE CHECK - scores / method names hidden')
    draw.text((18,12),title,font=big,fill='black')
    draw.text((18,45),'Cyan: 5x5 outer frame. '+('Magenta: center token.' if a.reveal else 'Gray: center 3x3 removed from display.')+' Top: full H view. Bottom: 9x9 zoom.',font=font,fill='black')
    specs=[('QUERY',point['image_id'],point['cell'])]
    for j,cand in enumerate(candidates):
        d=cand['donor'];label=chr(65+j)
        if a.reveal:label+=f" {cand['arm']} {d['d_ctx']:.3f}/{d['d_ctr']:.3f}"
        specs.append((label,d['image_id'],[d['tile'],d['row'],d['col']]))
    for j,(label,image,cell) in enumerate(specs):
        x=18+j*280;draw.text((x,82),label,font=font,fill='black')
        full,zoom=panel(image,cell);sheet.paste(full,(x,112));sheet.paste(zoom,(x,384))
    sheet.save(directory/(opaque+'.jpg'),quality=94)
    key.append(dict(opaque_id=opaque,point_id=point['point_id'],point_index=i,
                    candidates={chr(65+j):c for j,c in enumerate(candidates)}))
(P/'blind_key.json').write_text(json.dumps(key,indent=2)+'\n')
print('Rendered',len(points),'sheets in',directory,'without printing scores.')
