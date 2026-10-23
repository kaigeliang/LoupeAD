"""Materialize reviewed new-class bytes in this clone and pin execution assets."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.visa12_baselines.common import DATA,RUN,OUT,PROTOCOL,MANIFEST,read,save,sha,protocol,assure_identity,WEIGHTS


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,required=True);args=ap.parse_args()
    start=time.monotonic();p,m=protocol();RUN.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    if DATA.is_symlink() or not DATA.resolve().is_relative_to(ROOT):raise RuntimeError('Data destination must be isolated')
    expected={}
    for s in m['samples']:
        expected[s['image']]=s['image_audit']['sha256']
        if s['mask']:expected[s['mask']]=s['mask_audit']['sha256']
    free=shutil.disk_usage(ROOT).free
    if free < p['resources']['minimum_free_disk_gib']*1024**3:raise RuntimeError('Insufficient planned disk reserve')
    archive_sha=sha(args.archive)
    if archive_sha!=read(ROOT/'research/course/visa12_v1/audit.json')['archive']['sha256']:raise RuntimeError('Archive no longer matches audited bytes')
    found=set();written=0
    with tarfile.open(args.archive,'r:') as tar:
        for member in tar:
            name=member.name.removeprefix('./')
            if name not in expected:continue
            if name in found or not member.isfile() or '..' in Path(name).parts or Path(name).is_absolute():raise RuntimeError('Unsafe or duplicate archive entry')
            payload=tar.extractfile(member).read()
            if hashlib.sha256(payload).hexdigest()!=expected[name]:raise RuntimeError('Materialization hash mismatch: '+name)
            dest=DATA/name
            if dest.is_symlink() or not dest.resolve().is_relative_to(DATA.resolve()):raise RuntimeError('Destination escapes isolated root')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                if sha(dest)!=expected[name]:raise RuntimeError('Existing data bytes differ: '+name)
            else:
                with dest.open('xb') as f:f.write(payload)
                written+=len(payload)
            found.add(name)
    if found!=set(expected):raise RuntimeError('Missing materialized data')
    sources=read(ROOT/'research/course/source_snapshots.json')
    for repo,pin in sources.items():
        for path,digest in pin['files'].items():
            if sha(ROOT/'third_party'/repo/path)!=digest:raise RuntimeError('Official source differs: '+repo+'/'+path)
    for path,digest in WEIGHTS.items():
        if sha(ROOT/path)!=digest:raise RuntimeError('Weight differs: '+path)
    ident=assure_identity()
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    value=dict(evidence_id='V12B-PREFLIGHT-001',evidence_type='OUR_EXPERIMENT',verification_status='VERIFIED',
               source_commit=source_commit,protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),
               identity_sha256=ident['identity_sha256'],data_root=str(DATA),archive=str(args.archive),archive_sha256=archive_sha,
               asset_files=len(found),image_count=len(m['samples']),bytes_written_this_invocation=written,free_disk_bytes=free,
               elapsed_seconds=time.monotonic()-start,source_pins=sources,weight_hashes=WEIGHTS,
               scope='New six raw bytes and source/weight identity; no GPU forward, model parity is separate')
    save(OUT/'preflight.json',value);print(json.dumps({k:value[k] for k in ['verification_status','asset_files','elapsed_seconds','source_commit']}))

if __name__=='__main__':main()
