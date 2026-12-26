#!/usr/bin/env bash
# One checkout per machine. Only publish-inputs, auto, roles, send, collect and finish write to the Hub.
set +x
set +a
set -euo pipefail
# Give the active credential only to the Hub process, never to Git, pip or training.
unset f3_hub_auth
f3_hub_auth=${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN F3_HF_DOWNLOAD_TOKEN F3_HF_UPLOAD_TOKEN F3_HF_TOKEN
umask 077
ulimit -c 0
app=$(cd "$(dirname "$0")" && pwd)
cd "$app/.."
export F3_ROOT=$PWD ST_GPUS=${ST_GPUS:-8}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
unset PYTHONPATH PYTHONOPTIMIZE F3_PY
mode=${1:-help}
case "$mode" in
    verify-inputs|publish-inputs) [[ $# == 2 ]] || { echo "Specify the path to inputs/"; exit 2; } ;;
    auto) [[ $# == 2 && ( $2 == pair-a || $2 == pair-b ) ]] || { echo 'Use auto pair-a or auto pair-b'; exit 2; } ;;
    send) [[ $# == 2 ]] || { echo 'Use send ROLE'; exit 2; } ;;
    package|prepare|pair-a|pair-b|control-a|control-b|collect|finish) [[ $# == 1 ]] || exit 2 ;;
    *) echo 'bash f3/cloud.sh verify-inputs DIR | publish-inputs DIR | package | prepare | auto pair-a|pair-b | pair-a | pair-b | collect | control-a | control-b | finish | send ROLE'
       exit 2 ;;
esac
[[ $ST_GPUS == 4 || $ST_GPUS == 8 ]] || exit 2
mkdir -p .work
exec 8>>.work/cloud.lock
flock -n 8 || { echo 'Another Hub operation is active in this checkout'; exit 3; }
git diff --quiet HEAD -- f3 tools/bootstrap.sh tools/f3_start.sh patches/simpletouch.patch || { echo 'Use a clean F3 release'; exit 2; }
[[ -z $(git ls-files --others --exclude-standard -- f3) ]] || { echo 'Unexpected files under f3/'; exit 2; }
py="$PWD/.venv/bin/python"
case "$mode" in
    verify-inputs|publish-inputs|package)
        py=${F3_HUB_PY:-$PWD/.work/hub/bin/python}
        ;;
esac
case "$mode" in
    verify-inputs|publish-inputs|package|prepare)
        if [[ ! -x $py ]]; then
            if [[ "$mode" != prepare && -n ${F3_HUB_PY:-} ]]; then echo "Invalid F3_HUB_PY";exit 2;fi
            base=${PYTHON311:-python3.11}
            if command -v "$base" >/dev/null; then
                "$base" -m venv "${py%/bin/python}"
            else
                uv venv --python 3.11 --seed "${py%/bin/python}"
            fi
        fi
        "$py" -c 'import sys;assert sys.version_info[:2]==(3,11)'
        if ! "$py" -c 'from importlib.metadata import version; assert version("huggingface_hub")=="0.36.2" and version("hf-xet")=="1.8.2"' 2>/dev/null; then
            if [[ "$mode" != prepare && -n ${F3_HUB_PY:-} ]]; then echo "Use a pinned Hub venv or unset F3_HUB_PY";exit 2;fi
            "$py" -m pip install --no-cache-dir 'huggingface_hub==0.36.2' 'hf-xet==1.8.2'
        fi ;;
    *)
        [[ -x $py && -s .work/job.json && -s audit.json ]] || { echo 'Run bash f3/cloud.sh prepare first'; exit 2; }
        bash f3/prepare.sh verify
        export PYTHONPATH="$PWD/src:$PWD/src/packages/openpi-client/src" ;;
esac
hub() {
    if [[ -n $f3_hub_auth ]]; then
        HF_TOKEN="$f3_hub_auth" "$py" -Bu f3/cloud.py "$@"
    else
        "$py" -Bu f3/cloud.py "$@"
    fi
}
train_role() {
    "$py" -B f3/hardware.py
    hub before "$1"
    bash f3/run.sh "$1"
    hub send "$1"
}
case "$mode" in
    prepare)
        hub prepare
        unset f3_hub_auth
        bash f3/setup.sh
        bash f3/run.sh test
        cp .work/job.json .work/prepared.tmp
        mv .work/prepared.tmp .work/prepared.json
        ;;
    auto)
        cmp -s .work/job.json .work/prepared.json || { echo 'Incomplete preparation'; exit 2; }
        action=$(hub next "$2")
        case "$action" in
            train) train_role "$2" ;;
            send) hub send "$2" ;;
            uploaded) echo "Verified existing $2 receipt. Skipping training." ;;
            *) echo 'Unknown transfer state'; exit 2 ;;
        esac
        hub collect-ready
        ;;
    pair-a|pair-b|control-a|control-b) train_role "$mode" ;;
    *) hub "$@" ;;
esac
