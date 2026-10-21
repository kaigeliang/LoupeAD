"""Read-only fixed-source screening; no model weights downloaded or executed."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/archive/20261021-before-course-review/research/outputs/model_screening_20261021'
CACHE = ROOT / 'cache/model_screening_20261021'
REPOS = ['CLendering/SubspaceAD', 'gaobb/AdaptCLIP', 'xuhai-chen/VAND-APRIL-GAN',
         'Mwxinnn/AA-CLIP', 'amazon-science/patchcore-inspection', 'xrli-U/MuSc',
         'openvinotoolkit/anomalib', 'zqhang/WinCLIP-pytorch']


def api(endpoint, raw=False):
    cmd = ['gh', 'api', endpoint]
    if raw:
        cmd += ['-H', 'Accept: application/vnd.github.raw+json']
    result = subprocess.run(cmd, capture_output=True, check=True)
    return result.stdout if raw else json.loads(result.stdout)


def screen(repo):
    name = repo.replace('/', '__')
    row = dict(requested_repo=repo, accessed_at_utc=datetime.now(timezone.utc).isoformat())
    try:
        meta = api('repos/' + repo)
        row.update(repo=meta['full_name'], url=meta['html_url'], branch=meta['default_branch'],
                   license=(meta.get('license') or {}).get('spdx_id'), homepage=meta['homepage'])
        head = api('repos/' + repo + '/commits/' + meta['default_branch'])
        row['commit'] = head['sha']
        tree = api('repos/' + repo + '/git/trees/' + head['sha'] + '?recursive=1')
        row['tree_truncated'] = tree['truncated']
        row['paths'] = [r['path'] for r in tree['tree'] if r['type'] == 'blob']
        row['checkpoint_files'] = [{k: r[k] for k in ['path', 'sha', 'size']} for r in tree['tree']
                                    if r['type'] == 'blob' and re.search(r'\.(pth|pt|ckpt|safetensors)$', r['path'])]
        readme = api('repos/' + repo + '/readme?ref=' + head['sha'], raw=True)
        path = CACHE / (name + '.README.md')
        path.write_bytes(readme)
        row.update(readme_cache=str(path.relative_to(ROOT)), readme_sha256=sha256(readme).hexdigest(),
                   official_links=sorted(set(re.findall(r'https?://[^\s<>\)\]"\']+', readme.decode()))))
        releases = api('repos/' + repo + '/releases?per_page=100')
        row['release_assets'] = [dict(tag=r['tag_name'], name=a['name'], bytes=a['size'],
                                      url=a['browser_download_url']) for r in releases for a in r['assets']]
        row['status'] = 'STATIC_SOURCE_SCREENED_NOT_RUNTIME_VERIFIED'
    except Exception as error:
        row.update(status='ACCESS_ERROR', error=str(error))
    return row


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(screen, REPOS))
    (OUT / 'source_screening.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    for row in rows:
        print(row.get('repo', row['requested_repo']), row['status'], row.get('commit'),
              row.get('checkpoint_files', []), flush=True)


if __name__ == '__main__':
    main()
