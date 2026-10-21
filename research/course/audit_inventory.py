"""Stat pinning for immutable inputs during the full content-hash audit.

This does not replace the full audit. It lets report-only checks reuse its
successful result when every audited file is unchanged throughout and after it.
"""
from pathlib import Path
import argparse,hashlib,time
from .common import ROOT,RUN,PROTOCOL,MANIFEST,read,save,key,sha,protocol


def inventory():
    p,m=protocol();out=ROOT/'research/outputs/course_p1p2'
    samples=sorted((s for s in m['samples'] if s['role'] in ['calibration','test']),key=lambda s:s['image'])
    paths=[]
    for cid in sorted(read(out/'summary.json')):
        for s in samples:
            base=RUN/'predictions'/cid/s['class_name']/key(s['image'])
            paths.extend([base.with_suffix('.json'),base.with_suffix('.npz')])
    assert len(paths)==90480
    for cls in sorted(m['classes']):
        paths.extend(RUN/'ae'/cls/name for name in ['best.pth','learning_curve.json','training_complete.json'])
    paths.extend(RUN/name for name in ['ad_common448_parity.json','ad_native_ad448_parity.json','ac_common448_parity.json','ac_native_ac518_parity.json'])
    paths.extend(out/name for name in ['summary.json','metrics_by_class.json','evaluation_receipt.json'])
    paths.extend([PROTOCOL,MANIFEST,ROOT/'scripts/course/evaluate.py',ROOT/'research/course/metrics.py',ROOT/'research/course/operating.py'])
    digest=hashlib.sha256()
    for path in paths:
        s=path.stat();digest.update(f'{path.relative_to(ROOT)}\0{s.st_size}\0{s.st_mtime_ns}\0{s.st_ctime_ns}\0{s.st_ino}\n'.encode())
    return dict(files=len(paths),stat_sha256=digest.hexdigest(),fields='relative path, bytes, mtime_ns, ctime_ns, inode; content hashes are checked by the full base auditor')


def capture(pid):
    command=Path(f'/proc/{pid}/cmdline').read_bytes()
    assert b'scripts/course/verify_results.py' in command and b'--report-only' not in command
    receipt=ROOT/'research/outputs/course_p1p2/verification_receipt.json'
    source=RUN/'base_auditor_source.py';source.write_bytes((ROOT/'scripts/course/verify_results.py').read_bytes())
    value=inventory()
    save(RUN/'base_audit_input_snapshot.json',dict(status='INPUTS_PINNED_DURING_LIVE_FULL_AUDIT',captured_unix=time.time(),base_process_pid=pid,base_process_command_sha256=hashlib.sha256(command).hexdigest(),base_auditor_source_sha256=sha(source),prior_receipt_sha256=sha(receipt) if receipt.exists() else None,protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),inventory=value))
    print('Pinned full-audit inputs',value['files'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--capture-base-pid',type=int,required=True);capture(parser.parse_args().capture_base_pid)
