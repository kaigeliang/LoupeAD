"""Preparation-only entry point. No inference mode and no torch import."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.diagnostics.common import preflight

if __name__ == '__main__':
    if sys.argv[1:] != ['--preflight']:
        raise SystemExit('WAIT_FOR_USER_GPU_COMMAND: only --preflight is enabled')
    print(json.dumps(preflight(), indent=2))
