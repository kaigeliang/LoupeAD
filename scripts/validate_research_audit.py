#!/usr/bin/env python3
"""CPU-only artifact integrity checks; no scientific claim/reproduction validation."""
from pathlib import Path
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research/archive/20261021-before-course-review/research/outputs'
required = ['papers/anomalydino.md', 'papers/anomalyclip.md', 'papers/remp_ad.md',
            'evidence_ledger.csv', 'failure_matrix.csv', 'code_audit.md',
            'related_work_overlap.md', 'search_log.md', 'comparison_protocol.md',
            'candidate_directions.md', 'pilot_protocol.md', 'RESEARCH_DECISION.md',
            'source_manifest.json', 'code_manifest.json', 'course_source_audit.md',
            'version_comparison.md', 'claims_disposition.md']
for name in required:
    assert (OUT / name).stat().st_size > 0, name
with (OUT / 'evidence_ledger.csv').open(newline='') as f:
    reader = csv.DictReader(f)
    evidence = list(reader)
    assert len(reader.fieldnames) == 13
ids = {row['evidence_id'] for row in evidence}
assert len(ids) == len(evidence)
for row in evidence:
    assert None not in row and all(value is not None for value in row.values())
    assert row['verification_status'] in {'VERIFIED', 'UNVERIFIED', 'CONTRADICTED', 'BLOCKED'}
    assert row['evidence_type'] in {'AUTHOR_LIMITATION', 'AUTHOR_RESULT', 'LATER_PAPER_DIAGNOSIS',
                                    'CODE_OBSERVATION', 'OUR_HYPOTHESIS', 'OUR_EXPERIMENT'}
    assert row['evidence_type'] != 'OUR_EXPERIMENT', 'This audit has no model experiments'
    if row['evidence_type'] == 'OUR_HYPOTHESIS':
        assert row['verification_status'] == 'UNVERIFIED'
with (OUT / 'failure_matrix.csv').open(newline='') as f:
    reader = csv.DictReader(f)
    failures = list(reader)
    assert len(reader.fieldnames) == 15
for row in failures:
    assert None not in row and all(value is not None for value in row.values())
    assert set(row['evidence_ids'].split(';')).issubset(ids), row['failure_id']
# Optional local-cache checks: third-party sources are deliberately not committed.
code_sources = json.loads((OUT / 'code_manifest.json').read_text())
repo_paths = {value['repo'].removeprefix('https://github.com/'): value
              for value in code_sources.values()}
code_links = 0
for name in required:
    text = (OUT / name).read_text()
    for owner_repo, commit, file, start, end in re.findall(
            r'https://github.com/([^/]+/[^/]+)/blob/([0-9a-f]{40})/([^#\s)]+)#L(\d+)(?:-L(\d+))?', text):
        assert owner_repo in repo_paths and commit == repo_paths[owner_repo]['commit']
        local = ROOT / 'third_party' / owner_repo.split('/')[-1] / file
        if local.exists():
            assert 1 <= int(start) <= int(end or start) <= len(local.read_text().splitlines()), (name, file, start, end)
        code_links += 1
sources = json.loads((OUT / 'source_manifest.json').read_text())
checked_hashes = 0
for source in sources:
    local = ROOT / source['local_cache']
    if local.exists():
        assert hashlib.sha256(local.read_bytes()).hexdigest() == source['sha256'], source['id']
        checked_hashes += 1
print(json.dumps({'status': 'PASS', 'required_outputs': len(required), 'evidence_rows': len(evidence),
                  'failure_rows': len(failures), 'pinned_code_links_checked': code_links,
                  'source_hashes_checked': checked_hashes,
                  'scope': 'artifact integrity only; no model inference or scientific reproduction'}, indent=2))
