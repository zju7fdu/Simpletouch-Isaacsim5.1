"""Exercise the actual train.fit loop with tiny parameters instead of S0, on four or eight CPU ranks."""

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
    dist.init_process_group(
        "gloo", init_method=f"file://{folder}/store", rank=rank, world_size=train.WORLD
    )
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
        global_step = train.update(p, dry, eng, Synthetic("train"), stats["order"][0], 0, stats)
        # Compare the production reduction against a single-process full batch.
        ref = make()
        parts = [
            synthetic_loss(p, ref, Synthetic("train")[j], train.SEED + pos, stats)
            for pos, j in enumerate(stats["order"][0])
        ]
        action = sum(x[0] for x in parts if x[0] is not None) / 2
        future = sum(x[1] for x in parts) / 8
        # Each microbatch backward rounds its expert gradients to BF16 before
        # conversion to the FP32 accumulator, exactly as in Engine.accumulate.
        expected = [torch.zeros_like(v, dtype=torch.float32) for v in ref.values()]
        for la, lf, _, _ in parts:
            loss = (0 if la is None else la / 2) + train.AUX * lf / 8
            for acc, g in zip(
                expected, torch.autograd.grad(loss, list(ref.values()), allow_unused=True)
            ):
                if g is not None:
                    acc.add_(g.float())
        assert abs(global_step["action"] - action.item()) < 1e-6
        assert abs(global_step["future"] - future.item()) < 1e-6
        for family, grad in zip(("action", "tactile", "head"), expected):
            assert abs(global_step["diagnostic"][family]["norm"] - grad.abs().item()) < 1e-6, (
                family,
                global_step,
                expected,
            )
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
        mp.start_processes(worker, args=(folder,), nprocs=train.WORLD, start_method="spawn")
    print(
        f"PASS Gloo {train.WORLD} ranks: serial reference, sparse SUM, dry update, 43 steps, stop after 10, exact resume including AdamW state"
    )
