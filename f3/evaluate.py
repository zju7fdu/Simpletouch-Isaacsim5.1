"""All predictions are open loop. Never expose labels to the policy."""

import torch
import numpy as np
from factor_data import Factor, LABELS
from audit import queries, save, read
from network import cmd_tensor, encode, flow_loss, future_suffix, target


@torch.no_grad()
def predict(p, ds, i):
    s, r = ds[i], ds.rows[i]
    eps = np.random.default_rng(290000 + i).standard_normal((1, 50, 32), dtype=np.float32)
    a = p.infer_batch([s["observation"]], noise=eps)[0]
    assert a.shape == (50, 8) and np.isfinite(a).all()
    n = min(25, r["n"])
    e = (a[:n].astype(float) - s["executed"][:n].astype(float)) * 1e3
    jump = (a[0, :7].astype(float) - s["observation"]["observation/state"][:7].astype(float)) * 1e3
    rec = dict(
        row=i,
        n=n,
        id=r["id"],
        seg=r["seg"],
        role=r["role"],
        fork=r["fork"],
        jump=float(np.linalg.norm(jump)),
        first=float(np.linalg.norm(e[0, :7])),
        arm=float(abs(e[:, :7]).mean()),
        jaw=float(abs(e[:, 7]).mean()),
    )
    return rec, a


@torch.no_grad()
def exchange(p, head, ds, i, stats):
    g = ds.four(i)
    r = ds.forks[i]
    # Every cell shares the exact observation, confirmed by Factor.four.
    _, _, cm, ck = encode(p, g["RR"])
    dev = p._device
    for h in range(5, r["h"] + 1, 5):
        commands = {k: cmd_tensor(g[k], stats, h, dev) for k in LABELS}
        for src, s in g.items():
            seed = 510000 + i
            xt, tau, y = target(
                p._model,
                s,
                h,
                dev,
                np.random.default_rng(seed),
                torch.Generator(device=dev).manual_seed(seed),
            )
            z = {}
            for k, c in commands.items():
                v = future_suffix(p._model, head, cm, ck, xt, tau, c)
                z[k] = flow_loss(p._model, v, y).item()
            arm = ("F" if src[0] == "R" else "R") + src[1]
            jaw = src[0] + ("F" if src[1] == "R" else "R")
            yield dict(
                id=r["root"],
                key=r["key"],
                phase=r["phase"],
                span=h,
                src=src,
                real=z[src],
                arm_swap=z[arm],
                jaw_swap=z[jaw],
                arm_gap=z[arm] - z[src],
                jaw_gap=z[jaw] - z[src],
                **z,
            )


def evaluate(p, head, stats, out, rank, world, sync):
    ds = Factor("dev")
    rows = list(queries(ds.original))
    assert len(rows) == 152
    subset = rows[rank::world]
    results = [predict(p, ds.original, i) for i in subset]
    np.save(out / f"actions_{rank}.npy", np.stack([a for _, a in results]))
    save(out / f"windows_{rank}.json", [r for r, _ in results])
    if head is not None:
        swap = [
            r for i in range(rank, len(ds.forks), world) for r in exchange(p, head, ds, i, stats)
        ]
        save(out / f"swap_{rank}.json", swap)
    sync()
    if rank == 0:
        recs = []
        swaps = []
        for j in range(world):
            records = read(out / f"windows_{j}.json")
            actions = np.load(out / f"actions_{j}.npy", allow_pickle=False)
            recs.extend(zip(records, actions, strict=True))
            if head is not None:
                swaps.extend(read(out / f"swap_{j}.json"))
        recs.sort(key=lambda x: x[0]["row"])
        assert [r["row"] for r, _ in recs] == rows
        save(out / "final_dev.json", [r for r, _ in recs])
        np.save(out / "final_actions.npy", np.stack([a for _, a in recs]))
        if head is not None:
            assert len(swaps) == 172
            save(out / "swaps.json", swaps)
    sync()
