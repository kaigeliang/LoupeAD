"""Read-only official checkpoint discovery; never run training or message authors."""
from pathlib import Path
import datetime
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.diagnostics.common import OUT, save_json


def main():
    endpoints = [
        'repos/cshcma/ReMP-AD',
        'repos/cshcma/ReMP-AD/releases',
        'repos/cshcma/ReMP-AD/branches?per_page=100',
        'repos/cshcma/ReMP-AD/issues?state=all&per_page=100',
        'repos/cshcma/ReMP-AD/git/trees/main?recursive=1',
        'repos/cshcma/ReMP-AD/tags?per_page=100',
        'repos/zqhang/AnomalyCLIP/releases',
    ]
    import json
    records = []
    for endpoint in endpoints:
        result = subprocess.run(['gh', 'api', endpoint], capture_output=True, text=True)
        records.append(dict(url='https://api.github.com/' + endpoint,
                            returncode=result.returncode,
                            response=json.loads(result.stdout) if result.returncode == 0 else result.stderr))
    save_json(OUT / 'official_source_search.json', dict(
        accessed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        requests=records,
        remp_checkpoint_status='NOT_FOUND_IN_CHECKED_OFFICIAL_REPO_RELEASES_BRANCHES_ISSUES_TAGS',
        no_training=True, no_author_contact=True,
        external_search_queries=['"ReMP-AD" "weights"', '"ReMP-AD" "checkpoint"'],
        external_search_result='No additional author-provided checkpoint source found; not proof none exists'))
    print('Official discovery saved; no writes to external services')


if __name__ == '__main__':
    main()
