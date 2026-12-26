"""Small independent optimizer and collective check, no model, no data."""

from pathlib import Path
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from engine import Engine
from schedule import WORLD


def check_optimizer(rank, device):
    def make():
        return {
            k: torch.nn.Parameter(torch.ones(1, device=device))
            for k in ("action_in_proj.weight", "tactile_expert_in_proj.weight", "head.x")
        }

    world = dist.get_world_size()
    assert world in (4, 8)
    params = make()
    eng = Engine(params, 0.01, 1.0)
    a, t, h = params.values()
    logs = torch.tensor([float(rank)], device=device)
    eng.begin()
    for j in range(rank, 8, world):
        loss = (t * 0.2 + h * 0.3) / 8
        if j % 4 == 0:
            loss = loss + a * 0.1 / 2
        eng.accumulate(loss.sum())
    norm, diag = eng.finish(logs, audit=True)
    assert (
        logs.item() == world * (world - 1) // 2
        and abs(norm - (0.1**2 + 0.2**2 + 0.3**2) ** 0.5) < 1e-6
    )
    for name, want in zip(("action", "tactile", "head"), (0.1, 0.2, 0.3)):
        assert abs(diag[name]["norm"] - want) < 1e-6
    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp) / "toy.pt"
        torch.save(eng.state(), file)
        test = Engine(make(), 0.01, 1.0)
        test.restore(
            torch.load(file, map_location="cpu", mmap=True, weights_only=True), verify=True
        )
        for k, v in params.items():
            assert torch.equal(test.params[k], v)
            torch.testing.assert_close(v, torch.full_like(v, 0.99))


def cpu_worker(rank, folder):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{folder}/rendezvous", rank=rank, world_size=WORLD
    )
    try:
        check_optimizer(rank, "cpu")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        mp.start_processes(cpu_worker, args=(folder,), nprocs=WORLD, start_method="fork")
    print(
        f"PASS Gloo {WORLD} ranks, sparse local gradients, global denominators, optimizer save/reload"
    )
