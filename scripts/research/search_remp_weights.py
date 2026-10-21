"""Read-only public-source search. No torch, training, inference or author messages."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from html import unescape
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/archive/20261021-before-course-review/research/outputs/remp_weight_search_20261021'
CACHE = ROOT / 'cache/remp_weight_search_20261021'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []
        self.texts = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.hrefs.extend(v for k, v in attrs if k == 'href' and v)

    def handle_data(self, data):
        self.texts.append(data)


def fetch(spec):
    label, url, category = spec
    row = dict(label=label, url=url, category=category,
               fetched_at_utc=datetime.now(timezone.utc).isoformat())
    try:
        req = Request(url, headers={'User-Agent': 'P2ResearchSourceAudit/1.0'})
        with urlopen(req, timeout=30) as response:
            data = response.read(12 * 1024 * 1024 + 1)
            if len(data) > 12 * 1024 * 1024:
                raise ValueError('Response exceeds bounded metadata/source fetch')
            row.update(status=response.status, final_url=response.url,
                       content_type=response.headers.get('Content-Type'),
                       pagination_link=response.headers.get('Link'), bytes=len(data), sha256=sha256(data).hexdigest())
        suffix = ('.json' if 'json' in (row['content_type'] or '') else
                  '.pdf' if 'pdf' in (row['content_type'] or '') else '.html')
        cached = CACHE / (label + suffix)
        cached.write_bytes(data)
        row['local_cache'] = str(cached.relative_to(ROOT))
        text = data.decode('utf-8', errors='replace')
        if suffix == '.json':
            obj = json.loads(text)
            if isinstance(obj, list):
                row['result_count'] = len(obj)
                row['ids'] = [o.get('id') or o.get('name') or o.get('title') for o in obj if isinstance(o, dict)]
            else:
                row['response_type'] = 'object'
        elif suffix == '.html':
            parser = Links()
            parser.feed(text)
            row['links'] = sorted({urljoin(row['final_url'], href) for href in parser.hrefs
                                   if not href.startswith(('javascript:', 'mailto:', '#'))})
            visible = ' '.join(parser.texts)
            row['remp_mentions'] = len(re.findall(r'ReMP[-_ ]?AD|Retrieval.enhanced Multi.modal Prompt', visible, re.I))
            row['candidate_links'] = [link for link in row['links'] if re.search(
                r'remp|huggingface|drive\.google|pan\.baidu|\.pth(?:$|\?)|\.ckpt|safetensors', link, re.I)]
            if category == 'conference':
                # The target row is the evidence; do not track hundreds of other
                # papers' project URLs as if they were checkpoint candidates.
                target_rows = [r for r in re.findall(r'<tr\b[^>]*>.*?</tr>', text, re.I | re.S)
                               if 'ReMP-AD' in r]
                relevant = Links()
                relevant.feed(' '.join(target_rows))
                row['target_row_count'] = len(target_rows)
                row['target_row_has_project_page'] = 'Project Page' in ' '.join(target_rows)
                row['links'] = sorted({urljoin(row['final_url'], h) for h in relevant.hrefs})
        else:
            row['pdf_text_audit_pending'] = True
    except HTTPError as error:
        row.update(status=error.code, error=str(error))
    except Exception as error:
        row.update(status='ERROR', error=str(error))
    return row


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    specs = [
        ('guanglei_personal', 'https://ygjwd12345.github.io/', 'author_homepage'),
        ('guanglei_projects', 'https://ygjwd12345.github.io/projects/', 'author_homepage_link'),
        ('guanglei_publications', 'https://ygjwd12345.github.io/publications/', 'author_homepage_link'),
        ('iil_lab', 'http://en.iil.ac.cn/default.aspx', 'author_homepage_link'),
        ('iil_lab_https', 'https://en.iil.ac.cn/default.aspx', 'author_homepage_link'),
        ('guanglei_institutional', 'https://homepage.hit.edu.cn/yangguanglei?lang=en', 'author_homepage'),
        ('wangmeng_institutional', 'https://homepage.hit.edu.cn/wangmengzuo?lang=en', 'author_homepage'),
        ('wangmeng_chinese', 'https://homepage.hit.edu.cn/wangmengzuo', 'author_homepage'),
        ('yanli_personal', 'https://yan-liji.github.io/', 'author_homepage'),
        ('debin_institutional', 'https://homepage.hit.edu.cn/zhaodebin?lang=en', 'author_homepage'),
        ('hit_public_renderer_js', 'https://homepage.hit.edu.cn/scripts/homepage/home-teacher-show.js', 'public_page_renderer'),
        ('iccv_accepted', 'https://iccv.thecvf.com/Conferences/2025/AcceptedPapers', 'conference'),
        ('cvf_paper_page', 'https://openaccess.thecvf.com/content/ICCV2025/html/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.html', 'publisher'),
        ('cvf_paper', 'https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf', 'publisher_pdf'),
        ('cvf_supp', 'https://openaccess.thecvf.com/content/ICCV2025/supplemental/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_ICCV_2025_supplemental.pdf', 'publisher_pdf'),
        ('hf_cshcma_profile', 'https://huggingface.co/cshcma', 'unverified_candidate_profile'),
    ]
    for kind in ['models', 'datasets', 'spaces']:
        for term in ['ReMP-AD', 'ReMP_AD', 'ReMPAD', 'cshcma', 'Hongchi', 'ReMP']:
            specs.append((f'hf_{kind}_{term}', 'https://huggingface.co/api/' + kind + '?' +
                          urlencode(dict(search=term, limit=100)), 'hf_public_catalog'))
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch, specs))
    pdf_audits = []
    source_manifest = json.loads((ROOT / 'research/archive/20261021-before-course-review/research/outputs/source_manifest.json').read_text())
    for label, source_id in [('cvf_paper', 'remp'), ('cvf_supp', 'remp_supp')]:
        row = next(r for r in rows if r['label'] == label)
        if row['status'] != 200:
            continue
        pdf = ROOT / row['local_cache']
        text = subprocess.check_output(['pdftotext', '-layout', str(pdf), '-'], text=True)
        annotations = subprocess.check_output(['pdfinfo', '-url', str(pdf)], text=True)
        embedded = subprocess.check_output(['pdfdetach', '-list', str(pdf)], text=True)
        info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
        fixed = next(s for s in source_manifest if s['id'] == source_id)
        pdf_audits.append(dict(id=source_id, sha256=row['sha256'], url=row['url'],
            matches_previously_pinned_sha256=row['sha256'] == fixed['sha256'],
            pages=int(re.search(r'^Pages:\s+(\d+)', info, re.M)[1]),
            extracted_text_sha256=sha256(text.encode()).hexdigest(),
            literal_urls=re.findall(r'https?://[^\s<>]+', text),
            url_annotations_output=annotations.strip(), embedded_files_output=embedded.strip(),
            text_pages_with_urls=[i + 1 for i, page in enumerate(text.split('\f')) if re.search(r'https?://', page)]))
        row.pop('pdf_text_audit_pending', None)
    (OUT / 'pdf_link_audit.json').write_text(json.dumps(pdf_audits, indent=2) + '\n')
    dynamic = []
    base = fetch(('hit_base_js', 'https://homepage.hit.edu.cn/scripts/base.js', 'public_page_renderer'))
    rows.append(base)
    if base['status'] == 200:
        # Endpoint and teacher IDs come from the fetched public renderer/HTML.
        body_source = (CACHE / 'hit_base_js.html').read_text()
        endpoint = re.search(r"'getCLOB':\s*url\s*\+\s*'([^']+)'", body_source)[1]
        for label in ['wangmeng_chinese', 'debin_institutional']:
            raw_page = (CACHE / (label + '.html')).read_text()
            tid = re.search(r'data-tid="(\d+)"', raw_page)[1]
            url = urljoin('https://homepage.hit.edu.cn/', endpoint)
            result = dict(label=label, url=url, method='POST', form={'id': tid},
                          purpose='Read-only public page body rendering, no update operation')
            try:
                req = Request(url, data=urlencode({'id': tid}).encode(),
                              headers={'Content-Type': 'application/x-www-form-urlencoded'})
                with urlopen(req, timeout=25) as response:
                    data = response.read(4 * 1024 * 1024)
                    result['status'] = response.status
                cached = CACHE / (label + '_body.json')
                cached.write_bytes(data)
                obj = json.loads(data)
                text = unescape(obj) if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
                result.update(sha256=sha256(data).hexdigest(), bytes=len(data),
                              local_cache=str(cached.relative_to(ROOT)),
                              remp_mentions=len(re.findall(r'ReMP[-_ ]?AD|Retrieval.enhanced Multi.modal Prompt', text, re.I)),
                              relevant_urls=[u for u in re.findall(r'https?://[^\s"<>]+', text)
                                             if re.search(r'remp|cshcma|huggingface', u, re.I)])
            except Exception as error:
                result['error'] = str(error)
            dynamic.append(result)
    (OUT / 'dynamic_homepage_checks.json').write_text(json.dumps(dynamic, indent=2, ensure_ascii=False) + '\n')
    github = []
    for endpoint in ['users/cshcma', 'users/cshcma/repos?per_page=100',
                     'repos/cshcma/ReMP-AD', 'repos/cshcma/ReMP-AD/releases',
                     'repos/cshcma/ReMP-AD/issues?state=all&per_page=100',
                     'repos/cshcma/ReMP-AD/branches?per_page=100',
                     'repos/cshcma/ReMP-AD/tags?per_page=100',
                     'repos/cshcma/ReMP-AD/git/trees/main?recursive=1',
                     'users/ygjwd12345/repos?per_page=100',
                     'users/Yan-LiJI/repos?per_page=100']:
        call = subprocess.run(['gh', 'api', endpoint], capture_output=True, text=True)
        obj = json.loads(call.stdout) if call.returncode == 0 else call.stderr
        if '/repos?' in endpoint and isinstance(obj, list):
            obj = [{k: r.get(k) for k in ['name', 'html_url', 'description', 'homepage', 'pushed_at']}
                   for r in obj]
        github.append(dict(url='https://api.github.com/' + endpoint, returncode=call.returncode, response=obj))
    # Keep raw catalog responses only in ignored cache. The tracked receipt reports
    # broad-search counts and title-matching candidates, not unrelated account names.
    for row in rows:
        if row['category'] == 'hf_public_catalog' and row.get('ids'):
            row['target_named_candidates'] = [identifier for identifier in row.pop('ids')
                                              if identifier and re.search(r'remp[-_]?ad', identifier, re.I)]
    receipt = dict(schema='remp-expanded-weight-discovery-v1',
                   accessed_at_utc=datetime.now(timezone.utc).isoformat(),
                   requests=rows, github=github,
                   real_encoder_forwards=0, gpu_jobs=0, training_updates=0, author_messages=0,
                   conclusion='PENDING_MANUAL_REVIEW')
    (OUT / 'source_checks.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    for row in rows:
        print(row['label'], row['status'], row.get('result_count', ''),
              row.get('ids', row.get('candidate_links', [])), flush=True)


if __name__ == '__main__':
    main()
