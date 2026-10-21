#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$HOME/.cache/aiaa3201" "$HOME/venvs"
curl -fLsS --connect-timeout 20 --retry 3 https://astral.sh/uv/0.9.7/install.sh -o "$HOME/.cache/aiaa3201/uv-install.sh"
UV_NO_MODIFY_PATH=1 sh "$HOME/.cache/aiaa3201/uv-install.sh"
"$HOME/.local/bin/uv" python install 3.11.14
"$HOME/.local/bin/uv" venv --python 3.11.14 "$HOME/venvs/aiaa3201-p1p2"
"$HOME/.local/bin/uv" pip install --python "$HOME/venvs/aiaa3201-p1p2/bin/python" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$HOME/.local/bin/uv" pip install --python "$HOME/venvs/aiaa3201-p1p2/bin/python" numpy==1.26.4 scipy==1.14.1 scikit-learn==1.5.2 scikit-image==0.24.0 Pillow==11.0.0 faiss-cpu==1.9.0.post1 opencv-python-headless==4.10.0.84 ftfy==6.3.1 regex==2024.11.6 huggingface-hub==0.26.2 setuptools==75.6.0 thop==0.1.1.post2209072238 tabulate==0.9.0 tqdm==4.67.1 PyYAML==6.0.2 matplotlib==3.9.2 einops==0.8.1 pytest==8.3.4
"$HOME/.local/bin/uv" pip freeze --python "$HOME/venvs/aiaa3201-p1p2/bin/python" > "$HOME/.cache/aiaa3201/environment.freeze.txt"
printf 'BOOTSTRAP_COMPLETE\n'
