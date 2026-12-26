#!/usr/bin/env bash
# One node. Use a separate directory for each fixed experiment.
set -euo pipefail
umask 077
ulimit -c 0
app=$(cd "$(dirname "$0")" && pwd)
export F3_ROOT=${F3_ROOT:-$(dirname "$app")}
cd "$F3_ROOT"
[[ "$app" == "$PWD/f3" && -s manifest.sha256 && -d inputs && -d src ]] || { echo 'Run bash f3/setup.sh in the checkout with inputs first'; exit 2; }
export F3_ROOT=$PWD
mode=${1:-audit}
case $mode in audit|test|probe|signal|check|train|ablation|report) ;; *) echo 'bash f3/run.sh audit|test|probe|signal|check|train|ablation|report';exit 2;; esac
exec 9>>job.lock
flock -n 9 || { echo 'Another F3 job holds this directory';exit 3; }
mkdir -p logs
exec > >(tee -a "logs/${mode}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log") 2>&1
py=${F3_PY:-$PWD/.venv/bin/python}
test -x "$py" || { echo 'Run bash f3/setup.sh first';exit 2; }
unset PYTHONOPTIMIZE
export PYTHONPATH="$PWD/src:$PWD/src/packages/openpi-client/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export TORCH_COMPILE_DISABLE=1 TORCHINDUCTOR_COMPILE_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
echo "F3 $mode in $PWD"
if [[ -e .git ]]; then git rev-parse HEAD; fi
bash "$app/prepare.sh" verify
"$py" -Bu -c 'import sys,torch; assert __debug__ and sys.version_info[:2]==(3,11);assert torch.__version__=="2.7.0+cu128";print(sys.executable,torch.__version__)'
if [[ $mode == report ]]; then exec "$py" -Bu "$app/report.py"; fi
"$py" -Bu "$app/audit.py"
if [[ $mode == audit ]];then exec "$py" -Bu "$app/selftest.py";fi
if [[ $mode == test ]];then
    "$py" -Bu "$app/selftest.py"
    "$py" -Bu "$app/report_test.py"
    GLOO_SOCKET_IFNAME=lo "$py" -Bu "$app/resume_test.py"
    exit 0
fi
if [[ $mode == signal ]];then exec "$py" -Bu "$app/signal_check.py";fi
if [[ $mode == probe ]];then exec "$py" -Bu "$app/probe.py";fi
[[ ${ST_GPUS:-4} == 4 ]] || { echo 'Requires 4 visible H100 GPUs';exit 2; }
if [[ $mode == ablation ]];then
    [[ -s results/early/complete.json && -s results/late/complete.json && -s results/S0/complete.json ]] || { echo 'Ablation requires both complete paired runs';exit 2; }
fi
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
"$py" -Bu - <<'PY'
import torch,shutil
assert torch.cuda.device_count()==4,'Expose exactly four GPUs via CUDA_VISIBLE_DEVICES'
for i in range(4):
    p=torch.cuda.get_device_properties(i)
    assert 'H100' in p.name and p.total_memory>=75*2**30,(i,p)
    assert torch.cuda.mem_get_info(i)[0]>40*2**30,'Need free GPUs'
assert shutil.disk_usage('.').free>40*2**30,'Reserve >40 GiB for checkpoints after setup'
PY
"$py" -Bu "$app/selftest.py"
launch=("$py" -Bu -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 "$app/train.py")
"${launch[@]}" check
if [[ $mode == train || $mode == ablation ]]; then
    "${launch[@]}" "$mode"
    "$py" -Bu "$app/report.py"
fi
