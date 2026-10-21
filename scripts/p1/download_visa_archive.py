"""Fetch the official transport archive; preparation extracts selected P1 members only.

No image decoding, model import, inference or GPU access. Parts are resumable.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
URL = 'https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar'
EXPECTED_SIZE = 1929840640
EXPECTED_ETAG = '"05c830591a1172938cb714895c9e0cfb-113"'


def main():
    dest = ROOT / 'data/downloads/VisA_20220922.tar'
    parts = dest.parent / 'visa_parts'
    parts.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(URL, method='HEAD'), timeout=30) as r:
        assert int(r.headers['Content-Length']) == EXPECTED_SIZE
        assert r.headers['ETag'] == EXPECTED_ETAG, 'Official asset changed; inspect rather than replace'
    chunk = 16 * 1024 * 1024
    spans = [(i, start, min(start + chunk, EXPECTED_SIZE) - 1)
             for i, start in enumerate(range(0, EXPECTED_SIZE, chunk))]

    def get(span):
        i, start, end = span
        p = parts / f'{i:04d}'
        if not p.exists() or p.stat().st_size != end - start + 1:
            temp = p.with_suffix('.part')
            subprocess.run(['curl', '-fLsS', '--max-time', '120', '--retry', '2',
                            '-H', f'If-Match: {EXPECTED_ETAG}',
                            '--range', f'{start}-{end}', '-o', str(temp), URL], check=True)
            assert temp.stat().st_size == end - start + 1
            temp.replace(p)
        return i

    if not dest.exists():
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            for n, _ in enumerate(pool.map(get, spans), 1):
                if n % 8 == 0:
                    print(f'archive chunks verified: {n}/{len(spans)}', flush=True)
        temp = dest.with_suffix('.assembling')
        with temp.open('wb') as out:
            for i, _, _ in spans:
                with (parts / f'{i:04d}').open('rb') as src:
                    while block := src.read(4 * 1024 * 1024):
                        out.write(block)
        temp.replace(dest)
    assert dest.stat().st_size == EXPECTED_SIZE
    h = hashlib.sha256()
    with dest.open('rb') as f:
        while block := f.read(4 * 1024 * 1024):
            h.update(block)
    receipt = dict(url=URL, bytes=EXPECTED_SIZE, etag=EXPECTED_ETAG, sha256=h.hexdigest(),
                   publisher_checksum_available=False,
                   integrity='TLS + ETag/size + locally frozen SHA256; not publisher SHA attestation',
                   materialization='Transport archive cached; only selected P1 images will be extracted')
    (dest.parent / 'visa_download_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
