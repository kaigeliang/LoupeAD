import tarfile,io,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
paths=['candle/Data/Images/Anomaly/000.JPG', 'candle/Data/Images/Anomaly/031.JPG', 'capsules/Data/Images/Anomaly/029.JPG', 'chewinggum/Data/Images/Anomaly/032.JPG', 'chewinggum/Data/Images/Anomaly/033.JPG', 'chewinggum/Data/Images/Anomaly/037.JPG', 'candle/Data/Images/Anomaly/037.JPG', 'candle/Data/Images/Anomaly/039.JPG', 'candle/Data/Images/Anomaly/062.JPG', 'candle/Data/Images/Normal/0011.JPG', 'capsules/Data/Images/Normal/011.JPG', 'chewinggum/Data/Images/Normal/006.JPG']
out=Path('/tmp/cv_common_miss_visual');out.mkdir(exist_ok=True)
keys=set(paths)|{x.replace('/Images/','/Masks/').replace('.JPG','.png') for x in paths if '/Anomaly/' in x}
images={};hashes={}
with tarfile.open('/data/disk1/home/kgliang033/projects/aiaa3201/data/downloads/VisA_20220922.tar') as t:
 for m in t:
  k=m.name.removeprefix('./')
  if k in keys:
   b=t.extractfile(m).read();images[k]=Image.open(io.BytesIO(b)).convert('RGB');hashes[k]=hashlib.sha256(b).hexdigest()
assert set(images)==keys
for start in range(0,len(paths),4):
 subset=paths[start:start+4];canvas=Image.new('RGB',(1000,300*len(subset)),'white');draw=ImageDraw.Draw(canvas)
 for i,k in enumerate(subset):
  im=images[k].copy();im.thumbnail((490,265));canvas.paste(im,(0,i*300));mk=k.replace('/Images/','/Masks/').replace('.JPG','.png')
  if mk in images:
   mask=images[mk].convert("L").point(lambda v:255 if v>0 else 0).convert("RGB");mask.thumbnail((490,265));canvas.paste(mask,(500,i*300))
  draw.text((0,i*300+270),k,fill='black')
 canvas.save(out/('sheet%d.jpg'%(start//4)))
(out/'receipt.json').write_text(json.dumps({'paths':paths,'hashes':hashes},indent=2));print(len(paths),len(keys))
