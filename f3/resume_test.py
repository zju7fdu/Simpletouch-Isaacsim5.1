"""Exercise the actual train.fit loop with tiny parameters instead of S0, on four CPU ranks."""

import os

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import contextlib
import io
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import train
from distributed_test import check_optimizer
from audit import order, read


class Synthetic:
    def __init__(self, split):
        assert split == "train"
        self.forks = range(86)
        self.rows = [{"seg": v, "j": j} for j, v in enumerate(["RR", "RF", "FR", "FF"] * 86)]

    def __getitem__(self, j):
        return self.rows[j]


def make():
    return {
        k: torch.nn.Parameter(torch.tensor([x], dtype=d))
        for k, x, d in [
            ("action_in_proj.weight", 0.9, torch.bfloat16),
            ("tactile_expert_in_proj.weight", 0.6, torch.bfloat16),
            ("head.x", 0.1, torch.float32),
        ]
    }


def synthetic_loss(p, params, s, nonce, stats):
    a, t, h = (x.float().sum() for x in params.values())
    z = (s["j"] + nonce % 9) / 344
    future = (t + h - z).square()
    if s["seg"] != "RR":
        return None, future, None, None
    arm = (a + 0.1 * t - z).square()
    jaw = (a - z).square()
    return (7 * arm + jaw) / 8, future, arm, jaw


class StopAfterTen(Exception):
    pass


def worker(rank, folder):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{folder}/store", rank=rank, world_size=4)
    try:
        check_optimizer(rank, "cpu")
        train.RANK = rank
        train.Factor = Synthetic
        train.losses = synthetic_loss
        stats = dict(order=order(Synthetic("train")), jaw_weight=1.0)
        sig = {"method": "early", "test": True}
        p = SimpleNamespace(_device="cpu")
        a, b = Path(folder) / "unbroken", Path(folder) / "resumed"
        a.mkdir(exist_ok=True)
        b.mkdir(exist_ok=True)
        dry = make()
        eng = train.Engine(dry, train.LR, 1.0)
        eng.check_only = True
        train.update(p, dry, eng, Synthetic("train"), stats["order"][0], 0, stats)
        assert not eng.opt.state and all(
            torch.equal(v, w) for v, w in zip(dry.values(), make().values())
        )

        class Only(dict):
            mode = "action_only"

        ctrl = Only(make())
        engine = train.Engine(ctrl, train.LR, 1.0)
        first = train.update(p, ctrl, engine, Synthetic("train"), stats["order"][0], 0, stats)
        assert first["diagnostic"]["head"]["norm"] == 0
        assert torch.equal(ctrl["head.x"], make()["head.x"])
        x = make()
        with contextlib.redirect_stdout(io.StringIO()):
            train.fit(p, x, x, stats, a, sig)
            regular = train.update

            def stop(*args):
                if args[5] == 10:
                    raise StopAfterTen()
                return regular(*args)

            train.update = stop
            try:
                y = make()
                train.fit(p, y, y, stats, b, sig)
                raise AssertionError("Did not interrupt")
            except StopAfterTen:
                assert len(read(b / "progress.json")["history"]) == 10
            train.update = regular
            y = make()
            train.fit(p, y, y, stats, b, sig)
        dist.barrier()

        def load(d):
            c = read(d / "progress.json")
            f = d / c["checkpoint"]
            assert train.digest(f) == c["sha256"]
            return torch.load(f, weights_only=True, map_location="cpu")

        old, new = load(a), load(b)
        assert read(a / "fit.json") == read(b / "fit.json")
        assert old["history"] == new["history"] and len(old["history"]) == 43
        for k in x:
            assert torch.equal(x[k], y[k])
            assert torch.equal(old["master"][k], new["master"][k])
            assert torch.equal(y[k], new["master"][k].to(y[k].dtype))
        for j, item in old["optimizer"]["state"].items():
            for k, v in item.items():
                assert torch.equal(v, new["optimizer"]["state"][j][k])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        mp.start_processes(worker, args=(folder,), nprocs=4, start_method="spawn")
    print(
        "PASS Gloo 4 ranks: sparse SUM, dry update, 43 steps, stop after 10, exact resume including AdamW state"
    )
