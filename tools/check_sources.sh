#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
work=${S0_WORK:-$repo/.work}
(cd "$work/src"; sha256sum --quiet -c "$repo/configs/policy.sha256")
(cd "$work/IsaacLab/source/isaaclab/isaaclab"; sha256sum --quiet -c "$repo/configs/lab.sha256")
(cd "$work/UniVTAC"; sha256sum --quiet -c "$repo/configs/h1r.sha256")
(cd "$work/curobo"; sha256sum --quiet -c "$repo/configs/curobo.sha256")
echo "Verified policy, camera, control and sensor sources"
