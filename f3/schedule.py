"""Single-node jobs. Each process group always covers the same eight windows."""

import os

WORLD = int(os.environ.get("ST_GPUS", "4"))
if WORLD not in (4, 8):
    raise ValueError("ST_GPUS must be 4 or 8; do not turn a node count into a world size")

MAIN = ("S0", "late", "early")
ROLES = {
    "pair-a": ("S0", "late"),
    "pair-b": ("early",),
    "control-a": ("time",),
    "control-b": ("action_only",),
}
PLANS = {"train": MAIN, "ablation": MAIN + ("time", "action_only"), **ROLES}
