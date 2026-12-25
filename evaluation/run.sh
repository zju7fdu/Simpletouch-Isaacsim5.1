#!/usr/bin/env bash
# All outputs go to a fresh directory. This entry point never resumes historical runs.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/.." && pwd)
app=$repo/evaluation
export MODE=${1:-test}
case "$MODE" in
    test|check|hold|smoke) [[ $# -le 1 ]] || exit 2 ;;
    eval) [[ $# == 3 ]] || { echo 'Usage: bash evaluation/run.sh eval PLAN SHA256'; exit 2; } ;;
    *) echo 'Modes: test check hold smoke eval'; exit 2 ;;
esac
export S0_STAGE=${S0_WORK:-$repo/.work}
[[ $S0_STAGE == /* ]] || exit 2
export U="$S0_STAGE/UniVTAC" LAB_SRC="$S0_STAGE/IsaacLab/source/isaaclab/isaaclab"
export CKPT=${CKPT:-$S0_STAGE/inference/global_step_20000}
[[ $CKPT == /* ]] || { echo "CKPT must be absolute"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
unset PYTHONOPTIMIZE SIMPLETAC_HOST SIMPLETAC_PORT SIMPLETAC_EXECUTION_HORIZON SIMPLETAC_USE_TACTILE SIMPLETAC_TASK SIMPLETAC_TEMPORAL_ENSEMBLE
sim=${SIM_PY:-$(command -v python3)}
export SESSION=$(python3 -c 'import secrets;print(secrets.token_hex(16))')
bash "$repo/tools/check_sources.sh"
mkdir -p "$S0_STAGE/receipts"
export RECEIPT
RECEIPT=$(mktemp -d "$S0_STAGE/receipts/${MODE}.XXXXXXXX")
echo "$RECEIPT"
exec > >(tee "$RECEIPT/run.log") 2>&1
work=$S0_STAGE
if [[ $MODE == test ]];then exec "$sim" -Bu "$app/offline_tests.py";fi
if [[ $MODE == check ]];then exec "$sim" -Bu "$app/driver.py";fi
exec 9>>"$S0_STAGE/gpu.lock"
flock -n 9 || exit 3
if [[ $MODE == eval ]];then
    cp "$2" "$RECEIPT/plan.json"
    export PLAN="$RECEIPT/plan.json" DIGEST="$3"
    MODEL_SHA=$(cd "$app"; python3 -c 'from plan import *;import os;w=model_hash(Path(os.environ["CKPT"]));read_plan(os.environ["PLAN"],os.environ["DIGEST"],w);print(w)')
    export MODEL_SHA
    echo "$DIGEST" > "$RECEIPT/manifest.sha256"
fi
pid= gpu=
stop_children(){
    for child in "$pid" "$gpu"; do
        if [[ -n "$child" ]];then kill "$child" 2>/dev/null || true;wait "$child" 2>/dev/null || true;fi
    done
}
trap stop_children EXIT
trap 'exit 130' INT TERM
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv > "$RECEIPT/gpu.txt"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits -lms 200 > "$RECEIPT/gpu.csv" &
gpu=$!
if [[ $MODE == eval || $MODE == smoke ]];then
    [[ -s "$CKPT/_SUCCESS" ]] || { echo 'Missing exported checkpoint';exit 2; }
    export PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
    (
        source "$repo/training/env.sh"
        exec "$PY" -Bu "$app/service.py"
    ) > "$RECEIPT/server.log" 2>&1 &
    pid=$!
    for ((i=0;i<600;i++));do
        kill -0 "$pid" 2>/dev/null || { tail -25 "$RECEIPT/server.log";exit 1; }
        [[ -s "$RECEIPT/server.json" ]] && break
        sleep 1
    done
    test -s "$RECEIPT/server.json"
fi
source "$repo/tools/sim_paths.sh"
"$sim" -Bu "$app/driver.py" --portable-root "$S0_STAGE/kit" --/app/extensions/registryEnabled=false
test -s "$RECEIPT/$MODE.json"
python3 "$repo/tools/summarize.py" "$RECEIPT"
echo "PASS $MODE"
