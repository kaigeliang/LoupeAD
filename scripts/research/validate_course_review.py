#!/usr/bin/env python3
"""Validate literature provenance and reversible cleanup; no model imports or execution."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/literature_review'
ARCHIVE = ROOT / 'research/archive/20261021-before-course-review'
EXPECTED = {'mvtec', 'padim', 'patchcore', 'draem', 'cutpaste', 'dinov2',
            'anomalyclip', 'anomalydino', 'efficientad', 'mvtecad2',
            'remp', 'aprilgan', 'winclip', 'musc', 'aaclip', 'adaptclip',
            'subspacead', 'tokenclip', 'logsad', 'spdl', 'robustfsad', 'contamination'}


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


REPORT_VERSION_MANIFEST = 'research/archive/pr_merge_20261103/report_version_manifest.json'
REPORT_VERSION_SHA256 = '2392429ddcb6d1e590c922d615f32f14b27992519b4dd54d6242bdf25b13bd3a'


def validate_report_version(root):
    """Require the complete pinned tracked version, separate from legacy local files."""
    manifest = root / REPORT_VERSION_MANIFEST
    assert manifest.is_file() and digest(manifest) == REPORT_VERSION_SHA256, 'report version manifest identity'
    files = read_json(manifest)['files']
    assert files and all(name.startswith('report/') and '..' not in Path(name).parts for name in files)
    for name, expected in files.items():
        path = root / name
        assert path.is_file() and digest(path) == expected, 'tracked report version: ' + name
    return files


def main():
    sources = read_json(OUT / 'source_manifest.json')['sources']
    assert len({s['id'] for s in sources}) == len(sources)
    assert all(s['source_role'] in {'PRIMARY', 'SUPPLEMENT', 'VERSION_REFERENCE'} for s in sources)
    primary = {row['id'] for row in sources if row['source_role'] == 'PRIMARY'}
    assert primary == EXPECTED
    assert {p['id'] for p in read_json(ROOT / 'research/papers.json')['papers']} == EXPECTED
    checked_hashes = 0
    missing_cache = []
    for row in sources:
        assert row['url'].startswith('https://')
        assert len(row['sha256']) == 64
        assert row['text_pages_reviewed'] and row['reading_scope']
        assert not row['independently_reproduced']
        if 'pages' in row:
            assert all(1 <= p <= row['pages'] for p in row['text_pages_reviewed'])
        pdf = Path(row['local_cache'])
        if pdf.exists():
            assert digest(pdf) == row['sha256'], row['id']
            checked_hashes += 1
        else:
            missing_cache.append(row['id'])
        if row.get('text_sha256') and Path(row['text_cache']).exists():
            assert digest(Path(row['text_cache'])) == row['text_sha256']
    if '--require-local-sources' in sys.argv:
        assert not missing_cache, missing_cache
    evidence = list(csv.DictReader((OUT / 'evidence_ledger.csv').open()))
    ids = {row['evidence_id'] for row in evidence}
    assert len(ids) == len(evidence)
    source_ids = {s['id'] for s in sources}
    assert {row['paper_id'] for row in evidence} <= source_ids
    assert {row['paper_id'] for row in evidence} & primary == EXPECTED
    for row in evidence:
        assert row['evidence_type'] in {'AUTHOR_RESULT', 'AUTHOR_LIMITATION', 'OUR_HYPOTHESIS',
                                         'CODE_OBSERVATION', 'LATER_PAPER_DIAGNOSIS'}
        assert row['verification_status'] == ('UNVERIFIED' if row['evidence_type'] == 'OUR_HYPOTHESIS' else 'VERIFIED')
        assert row['location'] and row['setting']
    comparisons = list(csv.DictReader((OUT / 'comparison.csv').open()))
    assert len(comparisons) == len(EXPECTED)
    for row in comparisons:
        assert row['evidence_ids'] and set(row['evidence_ids'].split(';')) <= ids
    bibkeys = set(re.findall(r'@\w+\{([^,]+),', (OUT / 'references.bib').read_text()))
    assert bibkeys == EXPECTED, bibkeys
    review = (OUT / 'README.md').read_text()
    assert len(re.findall(r'^### \d+\.', review, re.M)) == 14  # Four concepts + ten reading cards.
    extension = (OUT / 'extended_review.md').read_text()
    assert len(re.findall(r'^### \d+\.', extension, re.M)) == 12
    assert set(re.findall(r'LR-[A-Z]+\d+', review + extension)) <= ids
    archive = read_json(ARCHIVE / 'archive_manifest.json')
    for row in archive['records']:
        target = ROOT / row['archived']
        assert target.is_file() and digest(target) == row['sha256'], row['original']
        if row['action'] == 'move':
            assert not (ROOT / row['original']).exists(), row['original']
    receipt = read_json(OUT / 'cleanup_receipt.json')
    report_version = validate_report_version(ROOT)
    versioned_protected = []
    protected = receipt['protected_file_hashes']
    missing_protected = []
    checked_protected = 0
    for row in protected:
        path = ROOT / row['path']
        if not path.exists():
            missing_protected.append(row['path'])
            continue
        assert path.is_file(), row['path']
        actual = digest(path)
        if actual == row['sha256']:
            checked_protected += 1
        else:
            assert report_version.get(row['path']) == actual, row['path']
            versioned_protected.append(row['path'])
    if '--require-protected-local-files' in sys.argv:
        assert not missing_protected, missing_protected
    # Check active navigation, not immutable historical Markdown's old relative paths.
    active_docs = [ROOT / p for p in ['README.md', 'AGENTS.md', 'TASKPLAN.md',
                   'docs/README.md', 'docs/TEAM_WORKFLOW.md', 'docs/RESEARCH_SCOPE.md', 'docs/DECISIONS.md',
                   'docs/COURSE_REQUIREMENTS.md', 'research/outputs/README.md']]
    active_docs += list(OUT.glob('*.md'))
    spatial_out = ROOT / 'research/outputs/spatial_cpu_prep'
    if (spatial_out / 'README.md').exists():
        active_docs.append(spatial_out / 'README.md')
    local_links = 0
    for path in active_docs:
        assert set(re.findall(r'LR-[A-Z]+\d+', path.read_text())) <= ids, str(path)
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text()):
            if target.startswith(('http:', 'https:', 'mailto:', '#')):
                continue
            dest = (path.parent / unquote(target.split('#')[0])).resolve()
            assert dest.exists(), (str(path.relative_to(ROOT)), target)
            local_links += 1
    log = read_json(OUT / 'reading_log.json')
    assert {p['id'] for p in log['papers']} == source_ids
    for source in sources:
        item = next(p for p in log['papers'] if p['id'] == source['id'])
        assert item['text_pages'] == source['text_pages_reviewed']
        assert item['visual_pages'] == source['visual_pages_reviewed']
    assert log['figure_inspection_complete']
    assert all(log[k] == 0 for k in ['new_encoder_forwards', 'new_gpu_jobs',
                                     'new_training_updates', 'new_confirmation_decodes'])
    extension_receipt = read_json(OUT / 'extension_validation.json')
    cached_code = read_json(ARCHIVE / 'research/outputs/model_screening_20261021/code_sources.json')
    code_checked = 0
    missing_code = []
    for row in cached_code:
        path = ROOT / row['local_cache']
        if path.exists():
            assert digest(path) == row['sha256'], row['path']
            code_checked += 1
        else:
            missing_code.append(row['local_cache'])
    if '--require-local-sources' in sys.argv:
        assert not missing_code, missing_code
    assert extension_receipt['cached_code_files_verified'] == len(cached_code)
    assert all(extension_receipt[k] == 0 for k in ['encoder_forwards', 'gpu_jobs',
                                                   'training_updates', 'confirmation_decodes'])
    spatial = None
    if (spatial_out / 'preparation_receipt.json').exists():
        spatial = read_json(spatial_out / 'preparation_receipt.json')
        for row in spatial['code_hashes']:
            assert digest(ROOT / row['path']) == row['sha256'], row['path']
        assert all(spatial[k] == 0 for k in ['new_encoder_forwards', 'gpu_jobs_started',
                                            'training_updates', 'real_image_decodes', 'confirmation_decodes'])
    print(json.dumps({'status': 'PASS', 'primary_papers': len(primary), 'source_hashes_checked': checked_hashes,
                      'missing_optional_local_pdfs': missing_cache, 'evidence_rows': len(evidence),
                      'hypotheses_unverified': sum(r['evidence_type'] == 'OUR_HYPOTHESIS' for r in evidence),
                      'comparison_rows': len(comparisons), 'bibliography_entries': len(bibkeys),
                      'archive_files_verified': len(archive['records']),
                      'protected_report_files_verified': checked_protected,
                      'tracked_report_version_files_verified': len(report_version),
                      'tracked_version_replaces_legacy_path': versioned_protected,
                      'missing_optional_protected_files': missing_protected,
                      'active_local_links_checked': local_links,
                      'cached_code_hashes_checked': code_checked,
                      'missing_optional_code_cache': missing_code,
                      'spatial_cpu_tests': spatial['tests']['passed'] if spatial else None,
                      'scope': 'artifact provenance and cleanup integrity only; no scientific reproduction'}, indent=2))


if __name__ == '__main__':
    main()
