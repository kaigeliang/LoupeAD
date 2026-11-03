"""Extract only frozen train-normal fit images from verified VisA tar."""
import argparse,hashlib,json,tarfile
from pathlib import Path,PurePosixPath
from common import ROOT,save_json,sha256

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
protocol=json.loads((ROOT/'research/outputs/scan_readout_screen_v1/protocol.json').read_text())
if sha256(__file__)!=protocol['materializer_sha256']:raise ValueError('MATERIALIZER_HASH_MISMATCH')
manifest_path=ROOT/'research/outputs/scan_readout_screen_v1/normal_fit_manifest.json'
if sha256(manifest_path)!=protocol['input_sha256'][str(manifest_path.relative_to(ROOT))]:raise ValueError('FIT_MANIFEST_HASH_MISMATCH')
archive=Path(protocol['archive_path']);expected=protocol['archive_sha256']
if sha256(archive)!=expected:raise ValueError('ARCHIVE_HASH_MISMATCH')
fit=json.loads(manifest_path.read_text());wanted={x['image']:x['sha256'] for group in fit['classes'].values() for x in group}
if len(wanted)!=128:raise ValueError('FIT_ID_COUNT')
found=[];root=ROOT/'data/visa_p1/raw'
with tarfile.open(archive,'r:') as tar:
 for member in tar:
    name=member.name.removeprefix('./')
    if name not in wanted:continue
    if not member.isfile() or '..' in PurePosixPath(name).parts or name.startswith('/'):raise ValueError('UNSAFE_ARCHIVE_MEMBER')
    payload=tar.extractfile(member).read()
    if hashlib.sha256(payload).hexdigest()!=wanted[name]:raise ValueError('SOURCE_IMAGE_HASH_MISMATCH:'+name)
    dest=root/name
    if dest.exists():raise ValueError('REFUSE_OVERWRITE:'+name)
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload)
    found.append({'image':name,'sha256':sha256(dest),'bytes':len(payload)})
if len(found)!=128 or set(x['image'] for x in found)!=set(wanted):raise ValueError('FIT_ARCHIVE_INCOMPLETE')
save_json(args.output,{'status':'PASS','files':found,'count':len(found),'archive_sha256':expected,'materializer_sha256':sha256(__file__),
  'scope':'Full uncompressed archive read for SHA, including bytes of reserved files. Only 128 explicitly selected train-normal image members individually extracted; no reserved image decoded or used in selection.'})
print('PASS frozen train-normal files:',len(found))
