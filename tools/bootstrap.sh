#!/usr/bin/env bash
# Fetch only the requested source trees. Refuse to patch a pre-existing checkout.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
work=${S0_WORK:-$repo/.work}
[[ "$work" == /* ]] || { echo "S0_WORK must be absolute"; exit 2; }
mkdir -p "$work"
checkout() {
    local name=$1 upstream=$2 rev=$3 patch=$4 dir="$work/$1"
    if [[ ! -e "$dir" ]]; then
        git init -q "$dir"
        git -C "$dir" remote add origin "https://github.com/$upstream.git"
        git -C "$dir" fetch --depth=1 origin "$rev"
        git -C "$dir" checkout -q --detach FETCH_HEAD
        if [[ -n "$patch" ]]; then
            git -C "$dir" apply --check "$repo/patches/$patch.patch"
            git -C "$dir" apply "$repo/patches/$patch.patch"
        fi
    fi
    [[ $(git -C "$dir" rev-parse HEAD) == "$rev" ]] || { echo "Unexpected revision for $name"; exit 1; }
}
case ${1:-all} in
    policy|sim|all) ;;
    *) echo "Usage: bash tools/bootstrap.sh [policy|sim|all]"; exit 2;;
esac
checkout src PIER-Lab/SimpleTouch 212506b298fad7828651d34dd678fa3b97cf6fd5 simpletouch
(cd "$work/src"; sha256sum --quiet -c "$repo/configs/policy.sha256")
if [[ ${1:-all} != policy ]]; then
    checkout IsaacLab isaac-sim/IsaacLab 3c6e67bb5c7ada942a6d1884ab69338f57596f77 isaaclab
    checkout UniVTAC univtac/UniVTAC 371fac67917307026be8f00869fcc1b61c623a9f univtac
    checkout curobo NVlabs/curobo ebb71702f3f70e767f40fd8e050674af0288abe8 curobo
    bash "$repo/tools/check_sources.sh"
fi
