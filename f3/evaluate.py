"""All predictions are open loop. Never expose labels to the policy."""

import torch
import numpy as np
from factor_data import Factor, LABELS
from audit import queries, save, read
from forecast import forecast, score_row
from network import ActionCondition, cmd_tensor, encode, flow_loss, future_suffix, target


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
    _, _, cm, ck = encode(p, g["RR"]["observation"])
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
            z, endpoint = {}, {}
            for k, c in commands.items():
                v = future_suffix(p._model, head, cm, ck, xt, tau, c)
                z[k] = flow_loss(p._model, v, y).item()
                endpoint[k] = flow_loss(p._model, v[:, -1:], y[:, -1:]).item()
            yield {**score_row(r, h, src, z), "endpoint": score_row(r, h, src, endpoint)}


def evaluate(p, head, stats, out, rank, world, sync):
    predict_touch = getattr(head, "mode", None) != "action_only"
    trained = head is not None and predict_touch
    ds = Factor("dev")
    rows = list(queries(ds.original))
    assert len(rows) == 152
    subset = rows[rank::world]
    results = [predict(p, ds.original, i) for i in subset]
    np.save(out / f"actions_{rank}.npy", np.stack([a for _, a in results]))
    save(out / f"windows_{rank}.json", [r for r, _ in results])
    if trained:
        swap = [
            r for i in range(rank, len(ds.forks), world) for r in exchange(p, head, ds, i, stats)
        ]
        save(out / f"swap_{rank}.json", swap)
    # S0's deployment policy has no command head. Its extra forward pass
    # measures how much of early's response is already present at initialization.
    if head is None:
        torch.manual_seed(1218)
        head = ActionCondition("early").to(p._device)
    if predict_touch:
        predictions = [
            r for i in range(rank, len(ds.forks), world) for r in forecast(p, head, ds, i, stats)
        ]
        save(out / f"forecasts_{rank}.json", predictions)
    sync()
    if rank == 0:
        recs = []
        swaps = []
        for j in range(world):
            records = read(out / f"windows_{j}.json")
            actions = np.load(out / f"actions_{j}.npy", allow_pickle=False)
            recs.extend(zip(records, actions, strict=True))
            if trained:
                swaps.extend(read(out / f"swap_{j}.json"))
        if predict_touch:
            forecasts = [r for j in range(world) for r in read(out / f"forecasts_{j}.json")]
            assert len(forecasts) == 172
            save(out / "forecasts.json", forecasts)
        recs.sort(key=lambda x: x[0]["row"])
        assert [r["row"] for r, _ in recs] == rows
        save(out / "final_dev.json", [r for r, _ in recs])
        np.save(out / "final_actions.npy", np.stack([a for _, a in recs]))
        if trained:
            assert len(swaps) == 172
            save(out / "swaps.json", swaps)
    sync()
