"""Public-image encoding/source qualification; no classifier or inference.

Usage: script SOURCE_PROTOCOL RAW_DIR NEW_OUTPUT_JSON
Records encoding, capture-time tags when present, and exact-file duplicates.
Does not infer acquisition groups from filenames or missing metadata.
"""
import sys
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, JpegImagePlugin, ExifTags

source,raw,out=map(Path,sys.argv[1:])
assert not out.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
cases=json.loads(source.read_text())['cases']
rows=[]
tags={271,272,305,306,36867,36868,42036}
for c in cases:
    path=raw/c['image']; assert sha(path)==c['image_sha256']
    with Image.open(path) as im:
        exif=im.getexif()
        nested=exif.get_ifd(34665) if 34665 in exif else {}
        all_exif=dict(exif);all_exif.update(nested)
        selected={ExifTags.TAGS.get(k,str(k)):str(v) for k,v in all_exif.items() if k in tags}
        encoding=dict(format=im.format,mode=im.mode,size=list(im.size),sampling=JpegImagePlugin.get_sampling(im) if im.format=='JPEG' else None,quantization_sha256=digest(im.quantization) if hasattr(im,'quantization') else None,progressive=bool(im.info.get('progressive',False)),icc_sha256=hashlib.sha256(im.info['icc_profile']).hexdigest() if im.info.get('icc_profile') else None)
        rows.append(dict(image=c['image'],category=c['category'],label=c['label'],fold=c['fold'],image_sha256=c['image_sha256'],encoding=encoding,encoding_signature=digest(encoding),exif_keys=sorted(ExifTags.TAGS.get(k,str(k)) for k in all_exif),capture_tags=selected))
groups=defaultdict(list)
for r in rows:groups[r['image_sha256']].append(r['image'])
summaries=[]
for cat in sorted({r['category'] for r in rows}):
    for label in (0,1):
        rs=[r for r in rows if r['category']==cat and r['label']==label]
        summaries.append(dict(category=cat,label=label,n=len(rs),encoding_signatures=dict(Counter(r['encoding_signature'] for r in rs)),with_exif=sum(bool(r['exif_keys']) for r in rs),with_capture_tags=sum(bool(r['capture_tags']) for r in rs),sizes=dict(Counter(str(r['encoding']['size']) for r in rs))))
result=dict(status='DESCRIPTIVE_SOURCE_QUALIFICATION_ONLY',source_sha256=sha(source),script_sha256=sha(__file__),rows=rows,summaries=summaries,exact_duplicate_groups=[v for v in groups.values() if len(v)>1],limits=['Equal JPEG settings do not establish equal cameras, batches, physical items or near-duplicate independence.','Missing EXIF cannot establish acquisition order; filename order is not verified capture order.','Metadata counts are not causal evidence or a detection method.'])
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
