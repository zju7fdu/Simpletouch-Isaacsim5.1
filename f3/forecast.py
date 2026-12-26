"""Paired generation starts at independent pure noise. Targets enter only the scorer."""

import torch
from network import future_suffix, cmd_tensor, encode, true_latents, pool_t3_spatial_tokens
from factor_data import LABELS


@torch.no_grad()
def generate(m, head, context, cache, commands, noise):
    x = noise.clone()
    for i in range(10):
        time = torch.full((len(x),), (10 - i) / 10, device=x.device)
        x = x - 0.1 * future_suffix(m, head, context, cache, x, time, commands)
    assert torch.isfinite(x).all()
    return x


def score_row(r, h, src, loss):
    assert set(loss) == set(LABELS)
    a, b = src
    other = {"F": "R", "R": "F"}
    arm, jaw = loss[other[a] + b], loss[a + other[b]]
    return dict(
        id=r["root"],
        key=r["key"],
        phase=r["phase"],
        span=h,
        src=src,
        real=loss[src],
        arm_swap=arm,
        jaw_swap=jaw,
        arm_gap=arm - loss[src],
        jaw_gap=jaw - loss[src],
        **loss,
    )


@torch.no_grad()
def forecast(p, head, ds, i, stats):
    group, r = ds.four(i), ds.forks[i]
    m, dev = p._model, p._device
    h = r["h"]
    _, current, cm, ck = encode(p, group["RR"]["observation"])
    persistence = m.normalize_tactile_expert_future(
        pool_t3_spatial_tokens(current, pool_grid=6).float()
    )[:, None]
    noise = torch.randn(
        (1, h // 5, 2, 37, 1024),
        device=dev,
        generator=torch.Generator(device=dev).manual_seed(710000 + i),
    )
    # Generate once per command. Causal masking protects h=5 on long forks.
    pred = {
        k: generate(m, head, cm, ck, cmd_tensor(group[k], stats, h, dev), noise) for k in LABELS
    }
    if head.mode == "time":
        for x in pred.values():
            torch.testing.assert_close(x, pred["RR"], rtol=0, atol=0)
    for src, sample in group.items():
        y = true_latents(m, sample, h, dev)
        # Retain signed margins in float64 even when a large common error dominates.
        mse = {
            k: (v.double() - y.double()).square().mean((-2, -1))[0].cpu().numpy()
            for k, v in {**pred, "persist": persistence}.items()
        }
        for j in range(h // 5):
            scores = {k: float(mse[k][j].mean()) for k in LABELS}
            yield {
                **score_row(r, 5 * (j + 1), src, scores),
                "left": float(mse[src][j, 0]),
                "right": float(mse[src][j, 1]),
                "persistence": float(mse["persist"][j].mean()),
            }
