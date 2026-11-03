import csv,hashlib,io,json,re,subprocess,tempfile,time
from pathlib import Path
from PIL import Image
p=Path('research/outputs/crossworktree_direction_audit_v1');proto=p/'pcb4_ocr_feasibility_protocol.json';d=json.loads(proto.read_text());out=Path('cache/pcb4_ocr_feasibility');out.mkdir(exist_ok=True);assert not (out/'receipt.json').exists();rows=[];start=time.monotonic();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
version=subprocess.check_output(['tesseract','--version'],text=True).splitlines()[0]
with tempfile.TemporaryDirectory(prefix='pcb4_ocr_') as tmp:
 for rec in d['inputs']:
  f=Path('cache/normal_peak_review/donor')/Path(rec['image']).name;assert sha(f)==rec['image_sha256'];im=Image.open(f).convert('RGB');hits=[];rr=[]
  for deg in [0,90,180,270]:
   x=Path(tmp)/'input.png';im.rotate(deg,expand=True).save(x)
   cp=subprocess.run(['tesseract',str(x),'stdout','-l','eng','--psm','11','tsv'],capture_output=True,text=True,timeout=20);assert cp.returncode==0,cp.stderr
   dest=out/(f.stem+'_'+str(deg)+'.tsv');dest.write_text(cp.stdout)
   words=[r for r in csv.DictReader(io.StringIO(cp.stdout),delimiter='\t') if r.get('text','').strip()]
   found=[r for r in words if re.sub('[^A-Z0-9]','',r['text'].upper())=='FC75'];hits+=found
   rr.append({'angle':deg,'file':dest.name,'sha256':sha(dest),'words':len(words),'fc75_hits':found})
  rows.append({'image':rec['image'],'fc75_detected':bool(hits),'views':rr});print(rec['image'],bool(hits),flush=True)
  assert time.monotonic()-start<120
result={'status':'OCR_SEALED_BEFORE_LABEL_JOIN','version':version,'protocol_sha256':sha(proto),'script_sha256':sha(Path(__file__)),'seconds':time.monotonic()-start,'calls':64,'rows':rows};(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
