#!/usr/bin/env bash
# Dedicated environment only. No global CUDA, driver, system or simulation changes.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "${F3_ROOT:-$here/..}"
[[ -s manifest.sha256 && -d src && -s inputs/s0.sha256 ]] || { echo "Use the private deployment folder";exit 2; }
base=${PYTHON311:-python3.11}
if [[ ! -x .venv/bin/python ]]; then
    if command -v "$base" >/dev/null; then
        "$base" -c 'import sys;assert sys.version_info[:2]==(3,11)'
        "$base" -m venv .venv
    elif command -v uv >/dev/null; then
        uv venv --python 3.11 --seed .venv
    else
        echo 'Need Python 3.11 with venv or uv (can download Python 3.11)'; exit 2
    fi
fi
unset PYTHONPATH PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1
py=$PWD/.venv/bin/python
"$py" -c 'import sys;assert sys.version_info[:2]==(3,11)'
"$py" -m pip install --no-cache-dir -U pip 'setuptools<81' wheel
"$py" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.0+cu128 torchvision==0.22.0+cu128
"$py" -m pip install --no-cache-dir -r "$here/requirements.txt"
"$py" -m pip check
"$py" -m pip freeze > environment.txt
"$py" -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.device_count())'
