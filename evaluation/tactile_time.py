"""Preserve clock values, aliases and sensor periods. Only timer storage changes."""

import torch
from contract import require


def clocks(task):
    pads = task._tactile_manager.tactiles
    require(len(pads) == 2, "expected two tactile sensors")
    for side, pad in pads.items():
        for name, obj in [("gel", pad.sensor), ("camera", pad.sensor.camera)]:
            for key in ("_timestamp", "_timestamp_last_update"):
                yield f"{side}.{name}.{key}", obj, key


def promote(task):
    tensors = {}
    result = {}
    for name, obj, key in clocks(task):
        previous = getattr(obj, key)
        require(
            previous.dtype in (torch.float32, torch.float64) and previous.numel() == 1,
            f"unexpected sensor clock {name}",
        )
        ptr = previous.data_ptr()
        if ptr not in tensors:
            tensors[ptr] = previous.double()
        precise = tensors[ptr]
        setattr(obj, key, precise)
        result[name] = dict(
            initial=float(previous.item()),
            old=str(previous.dtype),
            new=str(precise.dtype),
            period=float(obj.cfg.update_period),
        )
    verify(task)
    return result


def verify(task):
    for name, obj, key in clocks(task):
        require(getattr(obj, key).dtype == torch.float64, f"tactile timer reverted {name}")
