#!/bin/bash
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export S0="${S0_WORK:-$REPO/.work}"
[[ "$S0" == /* ]] || { echo "S0_WORK must be absolute"; exit 2; }
export ST="$S0/src"
export PY=${POLICY_PY:-$(command -v python3)}
export PYTHONPATH="$ST:$ST/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RAY_USAGE_STATS_ENABLED=0 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export SIMPLETOUCH_DATA_ROOT="$S0/train_data" SIMPLETOUCH_NORM_STATS_PATH="$S0/base/norm_stats.json" SIMPLETOUCH_BASE_MODEL_PATH="$S0/base"
export SIMPLETOUCH_T3_PATH="$S0/assets/t3_large" SIMPLETOUCH_TOKENIZER_PATH="$S0/assets/tokenizer.model"
export SIMPLETOUCH_FUTURE_CACHE_ROOT="$S0/cache"
export SIMPLETOUCH_TASK=insert_hole SIMPLETOUCH_PYTHON="$PY"
export PROFILE=s0_isaac51_insert_hole_rgb_v1
export EMBODIED_PATH="$ST/examples/sft"
export SIMPLETOUCH_OUTPUT_ROOT="${S0_OUTPUT:-$S0/output}"
cd "$ST"
export SIMPLETOUCH_NUM_GPUS=4 SIMPLETOUCH_GPU_PLACEMENT=0-3 SIMPLETAC_GPU_PLACEMENT=0-3
ARGS=(actor.micro_batch_size=8 actor.global_batch_size=64 "actor.model.openpi.tactile_preprocess_profile=$PROFILE" data.num_workers=2 runner.logger.experiment_name=s0_insert_hole_51)
