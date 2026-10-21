"""Cache selected pinned code and paper/asset metadata; never load model weights."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/archive/20261021-before-course-review/research/outputs/model_screening_20261021'
CACHE = ROOT / 'cache/model_screening_20261021'
PAPERS = ROOT / 'papers_downloaded'

FILES = {
 'CLendering/SubspaceAD': ['src/subspacead/config.py', 'src/subspacead/core/extractor.py',
   'src/subspacead/core/pca.py', 'src/subspacead/post_process/scoring.py', 'scripts/benchmark_few_shot.sh'],
 'gaobb/AdaptCLIP': ['test.py', 'scripts/test_adaptclip.sh', 'scripts/train_adaptclip.sh',
   'adaptcliplib/adaptclip.py', 'adaptcliplib/model_load.py'],
 'xuhai-chen/VAND-APRIL-GAN': ['test.py', 'test_few_shot.sh', 'train.sh', 'few_shot.py', 'model.py'],
 'Mwxinnn/AA-CLIP': ['test.py', 'train.py', 'forward_utils.py'],
 'amazon-science/patchcore-inspection': ['src/patchcore/backbones.py', 'src/patchcore/patchcore.py',
   'src/patchcore/common.py', 'src/patchcore/sampler.py', 'bin/run_patchcore.py'],
 'xrli-U/MuSc': ['models/musc.py', 'configs/musc.yaml'],
 'open-edge-platform/anomalib': ['src/anomalib/models/image/winclip/torch_model.py',
   'src/anomalib/models/image/winclip/lightning_model.py'],
 'zqhang/Accurate-WinCLIP-pytorch': ['reproduce_WinCLIP.py'],
}


def fetch_code(task):
    repo, commit, path = task
    result = subprocess.run(['gh', 'api', 'repos/' + repo + '/contents/' + path + '?ref=' + commit,
                             '-H', 'Accept: application/vnd.github.raw+json'], capture_output=True, check=True)
    data = result.stdout
    cached = CACHE / (repo.replace('/', '__') + '__' + path.replace('/', '__'))
    cached.write_bytes(data)
    return dict(repo=repo, commit=commit, path=path, local_cache=str(cached.relative_to(ROOT)),
                bytes=len(data), sha256=sha256(data).hexdigest(),
                url=f'https://github.com/{repo}/blob/{commit}/{path}')


def main():
    rows = json.loads((OUT / 'source_screening.json').read_text())
    tasks = [(r['repo'], r['commit'], path) for r in rows for path in FILES.get(r['repo'], [])
             if path in r['paths']]
    with ThreadPoolExecutor(max_workers=8) as pool:
        code = list(pool.map(fetch_code, tasks))
    (OUT / 'code_sources.json').write_text(json.dumps(code, indent=2) + '\n')
    paper_urls = {
      'subspacead_cvpr2026': 'https://openaccess.thecvf.com/content/CVPR2026/papers/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.pdf',
      'adaptclip_aaai2026': 'https://ojs.aaai.org/index.php/AAAI/article/download/42404/46365',
      'aprilgan_arxiv': 'https://arxiv.org/pdf/2305.17382',
    }
    papers = []
    for name, url in paper_urls.items():
        record = dict(id=name, url=url, accessed_at_utc=datetime.now(timezone.utc).isoformat())
        try:
            with urlopen(Request(url, headers={'User-Agent': 'P2ResearchSourceAudit/1.0'}), timeout=30) as f:
                data = f.read(20 * 1024 * 1024)
                record['status'] = f.status
            if not data.startswith(b'%PDF'):
                raise ValueError('Response is not a PDF')
            path = PAPERS / (name + '.pdf')
            path.write_bytes(data)
            text_path = CACHE / (name + '.txt')
            subprocess.run(['pdftotext', '-layout', str(path), str(text_path)], check=True)
            record.update(bytes=len(data), sha256=sha256(data).hexdigest(),
                          local_cache=str(path.relative_to(ROOT)), text_cache=str(text_path.relative_to(ROOT)))
        except Exception as error:
            record['error'] = str(error)
        papers.append(record)
    (OUT / 'paper_sources.json').write_text(json.dumps(papers, indent=2) + '\n')
    url = 'https://huggingface.co/api/models/csgaobb/AdaptCLIP?blobs=true'
    with urlopen(url, timeout=25) as f:
        metadata = json.load(f)
    (OUT / 'adaptclip_hf_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Cached pinned code/papers and official HF metadata only; weights download=0, forward=0, training=0')


if __name__ == '__main__':
    main()
