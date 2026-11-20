"""Render sealed matches for inspection. No model, parameter search or predictions."""
import json,hashlib,collections,functools,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).parent; cases=json.loads((O/'cases.json').read_text()); nb=json.loads((O/'normal_bundle.json').read_text())
assert hashlib.sha256((O/'normal_view_hashes.json').read_bytes()).hexdigest()==nb['lineage']['view_hash_manifest_sha256_by_branch']['H']
nh={r['image_id']:r['view_payload_sha256'] for r in json.loads((O/'normal_view_hashes.json').read_text())}
for image,h in json.loads((O/'input_hashes.json').read_text()).items(): assert hashlib.sha256((O/'rgb'/image).read_bytes()).hexdigest()==h
fontpath='/System/Library/Fonts/Supplemental/Arial.ttf'
F=ImageFont.truetype(fontpath,18);S=ImageFont.truetype(fontpath,15);B=ImageFont.truetype(fontpath,24)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def boxes(w,h):
 cw,ch=round(4*w/7),round(4*h/7);return [(x,y,x+cw,y+ch) for y in (0,h-ch) for x in (0,w-cw)]
@functools.lru_cache(maxsize=90)
def views(image,condition='clean'):
 src=Image.open(O/'rgb'/image).convert('RGB');a=np.array(src);h,w=a.shape[:2]
 if condition in ['dim_070','bright_130']: a=np.clip(np.rint(a.astype(np.float64)*(.7 if condition=='dim_070' else 1.3)),0,255).astype(np.uint8)
 elif condition=='shift_12_m8':
  dx,dy=round(12*w/448),round(-8*h/448)
  def reflect(x,n):
   y=x%(2*n-2);return np.where(y<n,y,2*n-2-y)
  a=a[reflect(np.arange(h)-dy,h)[:,None],reflect(np.arange(w)-dx,w)[None,:]]
 img=Image.fromarray(a);vs=[img.crop(b).resize((448,448),Image.Resampling.BILINEAR) for b in boxes(w,h)]
 return img,vs
checks=[]
for q in cases:
 img,vs=views(q['image_id'],q['condition']);md=q['metadata'];assert sha(np.array(img))==md['transformed_rgb_payload_sha256']
 assert [sha(np.array(v)) for v in vs]==md['view_payload_sha256'];checks.append(q['case_id'])
for image in {d['image_id'] for q in cases for arm in ['ContextNormal','CenterNormal'] for r in q['matches'][arm] for d in r['donors']}:
 assert [sha(np.array(v)) for v in views(image)[1]]==nh[image],image

def patch(image,cond,cell,scale=2):
 t,r,c=cell;v=views(image,cond)[1][t];crop=v.crop(((c-4)*14,(r-4)*14,(c+5)*14,(r+5)*14)).resize((126*scale,126*scale),Image.Resampling.NEAREST)
 d=ImageDraw.Draw(crop);d.rectangle((2*14*scale,2*14*scale,7*14*scale-1,7*14*scale-1),outline='#00d9ff',width=2)
 d.rectangle((4*14*scale,4*14*scale,5*14*scale-1,5*14*scale-1),outline='#ff36ce',width=2)
 return crop

def choose(q):
 rows=q['matches']['ContextNormal'];th=q['thresholds']['ContextNormal'];used=set();selected=[]
 groups=[('largest context distance',rows,lambda x:x['C']/th['t_ctx']),('largest center distance',rows,lambda x:x['R']/th['t_ctr']),('context FAIL / center PASS',[r for r in rows if r['C']>th['t_ctx'] and r['R']<=th['t_ctr']],lambda x:x['C']/th['t_ctx']),('context PASS / center FAIL',[r for r in rows if r['C']<=th['t_ctx'] and r['R']>th['t_ctr']],lambda x:x['R']/th['t_ctr']),('supported example',[r for r in rows if r['supported']],lambda x:-max(x['C']/th['t_ctx'],x['R']/th['t_ctr']))]
 for name,rs,key in groups:
  rs=sorted(rs,key=lambda r:(-key(r),r['cell']))
  r=next((r for r in rs if tuple(r['cell']) not in used),None)
  if r is not None:used.add(tuple(r['cell']));selected.append((name,r))
 return selected
out=O/'sheets';out.mkdir(exist_ok=True);statistics=[]
for q in cases:
 rows=q['matches']['ContextNormal'];th=q['thresholds']['ContextNormal'];ct=collections.Counter(('pass' if r['supported'] else 'context_only' if r['C']>th['t_ctx'] and r['R']<=th['t_ctr'] else 'center_only' if r['C']<=th['t_ctx'] else 'both') for r in rows)
 selected=choose(q);W=1420;H=410+len(selected)*330;sheet=Image.new('RGB',(W,H),'#f5f6f8');d=ImageDraw.Draw(sheet)
 d.text((18,12),f"{q['case_id']}  normal/{Path(q['image_id']).name}  {q['condition']}  (normal image, false alarm)",font=B,fill='black')
 orig=views(q['image_id'],q['condition'])[0].resize((336,336));overlay=orig.copy();od=ImageDraw.Draw(overlay)
 for r in rows:
  t,y,x=r['cell'];b=q['metadata']['boxes_canvas_half_open'][t];cx=(b[0]+(x+.5)*(b[2]-b[0])/32)*.75;cy=(b[1]+(y+.5)*(b[3]-b[1])/32)*.75
  od.rectangle((cx-2,cy-2,cx+2,cy+2),fill=('#22d27a' if r['supported'] else '#f43535'))
 sheet.paste(overlay,(18,52));sheet.paste(orig,(368,52))
 lines=[f"Union of eligible-seed cells: {len(rows)}",f"PASS {ct['pass']} | context-only FAIL {ct['context_only']}",f"center-only FAIL {ct['center_only']} | BOTH FAIL {ct['both']}",f"t_context={th['t_ctx']:.6f}; t_center={th['t_ctr']:.6f}",f"HF seeds: {[x['seed'] for x in q['observations']]}",'Red/green: failed/passed nominal token centers.','Cyan box: 5x5 neighborhood outer frame.','Magenta box: center token (14x14 view pixels).','Patch panels show 9x9 tokens for orientation.','Token boxes are NOT exact ViT receptive fields.','Rows selected by fixed recorded-distance rules.']
 for j,line in enumerate(lines):d.text((725,70+j*26),line,font=F,fill='black')
 panels=[]
 clook={tuple(r['cell']):r for r in q['matches']['CenterNormal']}
 for i,(name,r) in enumerate(selected):
  y=410+i*330;d.text((18,y),f"{i+1}. {name} | tile,row,col={r['cell']} | C/t={r['C']/th['t_ctx']:.2f}, R/t={r['R']/th['t_ctr']:.2f}",font=F,fill='black')
  donors=r['donors'];centers=clook[tuple(r['cell'])]['donors']; specs=[('QUERY',q['image_id'],q['condition'],r['cell'],None)]+[(f'Context donor {j+1}',v['image_id'],'clean',[v['tile'],v['row'],v['col']],v) for j,v in enumerate(donors)]+[(f'Center donor {j+1}',v['image_id'],'clean',[v['tile'],v['row'],v['col']],v) for j,v in enumerate(centers)]
  for j,(title,image,cond,cell,donor) in enumerate(specs):
   x=18+j*280;d.text((x,y+28),title+' '+Path(image).stem,font=F,fill='black');sheet.paste(patch(image,cond,cell),(x,y+52))
   if donor:d.text((x,y+307),f"ctx {donor['d_ctx']:.3f}  ctr {donor['d_ctr']:.3f}",font=S,fill='black')
  panels.append(dict(selection=name,cell=r['cell'],C=r['C'],R=r['R'],supported=r['supported'],donors=donors))
 sheet.save(out/(q['case_id']+'.jpg'),quality=92)
 statistics.append(dict(case_id=q['case_id'],image=q['image_id'],condition=q['condition'],counts=dict(ct),cells=len(rows),selected_panels=panels))
 # All matches, no visual selection: query / two ContextNormal donors.
 cellw=280;cellh=126;columns=5;allimg=Image.new('RGB',(columns*cellw,65+math.ceil(len(rows)/columns)*cellh),'white');ad=ImageDraw.Draw(allimg)
 ad.text((10,8),q['case_id']+' ALL recorded query / donor1 / donor2 patches',font=B,fill='black')
 ad.text((10,37),'Magenta=center; cyan=5x5 frame; S=both pass, C=context fail, R=center fail, B=both fail',font=S,fill='black')
 for i,r in enumerate(rows):
  x=(i%columns)*cellw;y=65+(i//columns)*cellh;tag='S' if r['supported'] else 'C' if r['C']>th['t_ctx'] and r['R']<=th['t_ctr'] else 'R' if r['C']<=th['t_ctx'] else 'B'
  ad.text((x+2,y),f"{i:02d} {r['cell']} {tag} {r['C']/th['t_ctx']:.1f}/{r['R']/th['t_ctr']:.1f}",font=S,fill='black')
  imgs=[patch(q['image_id'],q['condition'],r['cell'],1)]+[patch(v['image_id'],'clean',[v['tile'],v['row'],v['col']],1) for v in r['donors']]
  for j,im in enumerate(imgs):allimg.paste(im.resize((90,90),Image.Resampling.NEAREST),(x+j*92,y+23))
 allimg.save(out/(q['case_id']+'_all.jpg'),quality=92)
(O/'render_receipt.json').write_text(json.dumps(dict(query_transforms_and_views_hash_pass=checks,normal_view_hash_pass=True,source_rgb_count=62,normal_donor_images=50,case_statistics=statistics,scope='Post-hoc visual diagnosis of eligible FP only; no defect images; no new model forward or parameter changes.'),indent=2)+'\n')
print('Rendered',len(cases),'detail sheets and all-match sheets; all pixel hashes PASS')
