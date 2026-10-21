#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
TASK_ROOT="$PWD"
mkdir -p "$HOME/.cache/aiaa3201" "$HOME/venvs" "$TASK_ROOT/cache/hpc_wheels"
if ! test -x "$HOME/.local/bin/uv"; then
    curl -fLsS --connect-timeout 20 --max-time 180 --retry 3 https://astral.sh/uv/0.9.7/install.sh -o "$HOME/.cache/aiaa3201/uv-install.sh"
    UV_NO_MODIFY_PATH=1 sh "$HOME/.cache/aiaa3201/uv-install.sh"
fi
if test -x "$HOME/.local/share/aiaa3201/python311/bin/python3.11"; then
    TASK_PYTHON_BIN="$HOME/.local/share/aiaa3201/python311/bin/python3.11"
else
    "$HOME/.local/bin/uv" python install 3.11.14
    TASK_PYTHON_BIN=$("$HOME/.local/bin/uv" python find 3.11.14)
fi
if ! test -x "$HOME/venvs/aiaa3201-p1p2/bin/python"; then
    "$HOME/.local/bin/uv" venv --python "$TASK_PYTHON_BIN" "$HOME/venvs/aiaa3201-p1p2"
fi
"$HOME/.local/bin/uv" pip install --python "$HOME/venvs/aiaa3201-p1p2/bin/python" --find-links "$TASK_ROOT/cache/hpc_wheels" --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match -r research/course/requirements-server.lock.txt
"$HOME/.local/bin/uv" pip check --python "$HOME/venvs/aiaa3201-p1p2/bin/python"
printf 'BOOTSTRAP_COMPLETE\n'
