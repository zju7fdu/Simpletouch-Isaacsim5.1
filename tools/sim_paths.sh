# Source from a simulator-only process.
export PYTHONPATH="$work/curobo/src:$work/UniVTAC/third_party/TacEx/source/tacex_uipc/libuipc/python/src${PYTHONPATH:+:$PYTHONPATH}"
for pkg in isaaclab isaaclab_assets isaaclab_mimic isaaclab_tasks isaaclab_rl; do
    export PYTHONPATH="$work/IsaacLab/source/$pkg:$PYTHONPATH"
done
export LD_LIBRARY_PATH="$work/UniVTAC/third_party/TacEx/source/tacex_uipc/build/Release/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$work/UniVTAC/third_party/TacEx/source/tacex_uipc/build/Release/bin:$PYTHONPATH"
