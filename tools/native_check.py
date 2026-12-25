"""Check the CUDA extensions and the UIPC JSON conversion without spawning Kit."""

import sys
from importlib import metadata
import torch
import torch_scatter
import warp
from curobo.curobolib import (
    lbfgs_step_cu,
    kinematics_fused_cu,
    line_search_cu,
    tensor_step_cu,
    geom_cu,
)
import uipc, pyuipc

assert sys.version_info[:2] == (3, 11)
assert metadata.version("isaacsim") == "5.1.0.0" and warp.__version__ == "1.19.0"
assert isinstance(uipc.default_config(), dict) and hasattr(
    pyuipc.core, "FiniteElementStateAccessorFeature"
)
assert (
    torch_scatter.scatter_add(
        torch.tensor([1.0, 2.0], device="cuda"), torch.tensor([0, 0], device="cuda")
    ).item()
    == 3.0
)
for module in (lbfgs_step_cu, kinematics_fused_cu, line_search_cu, tensor_step_cu, geom_cu, pyuipc):
    print(module.__file__)
print("Native checks passed on", torch.cuda.get_device_name())
