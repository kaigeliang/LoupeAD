"""Read-only SHA audit of source files and exact target image overlap."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--target', type=Path, required=True)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    start = time.monotonic()
    manifest = json.loads(args.manifest.read_text())
    target = json.loads(args.target.read_text())
    jobs = []
    for sample in manifest['samples']:
        for kind in ('image', 'mask'):
            if sample.get(kind):
                jobs.append((sample[kind], sample[kind + '_audit']['sha256'], kind))
    def check(job):
        path, expected, kind = job
        try:
            actual = sha(args.root / path)
            return dict(path=path, kind=kind, sha256=actual, match=actual == expected)
        except OSError as e:
            return dict(path=path, kind=kind, match=False, error=str(e))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, jobs))
    target_by_sha = {}
    for case in target['cases']:
        target_by_sha.setdefault(case['image_sha256'], []).append(case['image'])
    overlaps = [dict(source=r['path'], target=target_by_sha[r['sha256']])
                for r in rows if r['kind'] == 'image' and r.get('sha256') in target_by_sha]
    failures = [r for r in rows if not r['match']]
    result = dict(status='PASS' if not failures and not overlaps else 'FAIL',
                  source_root=str(args.root), manifest_sha256=sha(args.manifest),
                  target_protocol_sha256=sha(args.target), source_images=len(manifest['samples']),
                  target_images=len(target['cases']), files_checked=len(rows),
                  failures=failures, exact_image_overlaps=overlaps,
                  seconds=time.monotonic()-start, workers=4,
                  limitations=['Exact bytes only; no near-duplicate or semantic identity test',
                               'Target identities taken from frozen protocol, not rehashed here',
                               'No new image decode or model inference',
                               'Scope is the 1202-case development cohort, not every VisA image'])
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if result['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
