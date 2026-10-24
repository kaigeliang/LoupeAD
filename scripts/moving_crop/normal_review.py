"""Render normal-only contact sheets with a fixed, model-reviewed product envelope."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
p=json.loads((ROOT/'research/outputs/p3_crop_boundary_v1/member_b/server_v2/b2_protocol.json').read_text())
ids=sorted(p['fit_ids']+p['validation_ids']+sum(p['references'].values(),[]))
out=ROOT/'cache/normal_review';out.mkdir(parents=True,exist_ok=True)
for off in range(0,len(ids),16):
    canvas=Image.new('RGB',(4*280,4*300),'white');d=ImageDraw.Draw(canvas)
    for i,image in enumerate(ids[off:off+16]):
        path=ROOT/'cache/normal_rgb'/image
        assert hashlib.sha256(path.read_bytes()).hexdigest()==p['input_sha256']['rgb/'+image]
        im=Image.open(path).convert('RGB').resize((280,280));draw=ImageDraw.Draw(im)
        draw.rectangle(tuple(round(v*280/448) for v in (80,150,370,390)),outline='red',width=2)
        x=(i%4)*280;y=(i//4)*300;canvas.paste(im,(x,y+20));d.text((x+5,y+2),f'{off+i:02} {Path(image).name}',fill='black')
    canvas.save(out/f'page{off//16+1}.png')
