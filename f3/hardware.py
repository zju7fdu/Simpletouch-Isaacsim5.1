"""One homogeneous single-node GPU allocation for the launcher and all F3 workers."""

import re
import shutil

import torch
import torch.distributed as dist

from schedule import WORLD

GIB = 2**30
# Match a product token. In particular, H200 must never match H20.
MODEL = re.compile(r"^(?:NVIDIA[ -]+)?(?:H20|H100)(?=$|[ -])", re.IGNORECASE)


def check_hardware(rank=None):
    """The launcher checks all cards. Each torchrun process opens only its own card."""
    count = torch.cuda.device_count()
    if count != WORLD:
        raise RuntimeError(f"Expose exactly {WORLD} GPUs via CUDA_VISIBLE_DEVICES, found {count}")
    if not dist.is_nccl_available():
        raise RuntimeError("F3 requires a PyTorch build with NCCL support")
    if rank is not None:
        if rank not in range(WORLD):
            raise RuntimeError(f"Invalid LOCAL_RANK {rank}")
        torch.cuda.set_device(rank)

    props = [torch.cuda.get_device_properties(i) for i in range(WORLD)]
    names = [p.name for p in props]
    if len(set(names)) != 1:
        raise RuntimeError(f"Use {WORLD} GPUs of the same model, found {names}")
    name = names[0]
    if not MODEL.match(name) or "MIG" in name.upper():
        raise RuntimeError(f"F3 requires {WORLD} full H20 or H100 GPUs, found {name}")
    for i, p in enumerate(props):
        if (p.major, p.minor) != (9, 0):
            raise RuntimeError(f"GPU {i} {name} has unexpected SM {p.major}.{p.minor}, need 9.0")
        if p.total_memory < 75 * GIB:
            raise RuntimeError(f"GPU {i} {name} needs at least 75 GiB total memory")

    cards = []
    for i in range(WORLD) if rank is None else [rank]:
        if rank is None:
            torch.cuda.set_device(i)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"GPU {i} {name} lacks native BF16 support")
        free = torch.cuda.mem_get_info(i)[0]
        if free <= 40 * GIB:
            raise RuntimeError(f"GPU {i} {name} has {free / GIB:.2f} GiB free, need >40 GiB")
        cards.append(
            dict(
                index=i,
                name=name,
                total_bytes=props[i].total_memory,
                free_bytes=free,
                sm="9.0",
                native_bf16=True,
            )
        )
    return cards


if __name__ == "__main__":
    for card in check_hardware():
        print(
            f"GPU {card['index']} {card['name']} SM {card['sm']} native BF16, "
            f"{card['free_bytes'] / GIB:.2f} GiB free"
        )
    if shutil.disk_usage(".").free <= 40 * GIB:
        raise RuntimeError("Reserve >40 GiB for checkpoints after setup")
