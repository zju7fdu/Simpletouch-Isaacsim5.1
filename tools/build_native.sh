#!/usr/bin/env bash
# Run in a dedicated Isaac Sim 5.1 Python environment after installing the SDK.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
work=${S0_WORK:-$repo/.work}
py=${SIM_PY:-$(command -v python3)}
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA toolkit matching torch}"
: "${VCPKG_ROOT:?Set VCPKG_ROOT to the bootstrapped vcpkg directory}"
export CMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=${MAX_JOBS:-4} CMAKE_BUILD_PARALLEL_LEVEL=${MAX_JOBS:-4}
[[ -x $CUDACXX && -f $CMAKE_TOOLCHAIN_FILE ]] || exit 2
bash "$repo/tools/check_sources.sh"
"$py" -c 'import sys, torch; assert sys.version_info[:2]==(3,11) and torch.cuda.is_available()'
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$("$py" -c 'import torch;print("%s.%s"%torch.cuda.get_device_capability(0))')}
export CMAKE_CUDA_ARCHITECTURES="${TORCH_CUDA_ARCH_LIST/./}"
tx="$work/UniVTAC/third_party/TacEx/source"
pip=("$py" -m pip install --no-build-isolation)
"${pip[@]}" --no-deps -e "$tx/tacex" -e "$tx/tacex_assets"
"${pip[@]}" --no-deps -e "$tx/tacex_uipc"
"${pip[@]}" --no-deps -e "$work/curobo"
source "$repo/tools/sim_paths.sh"
"$py" "$repo/tools/native_check.py"
