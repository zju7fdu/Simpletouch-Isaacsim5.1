"""Training-split only. Run the real 18-layer model, no optimizer step."""

import gc
import json
import torch
import numpy as np
from audit import WORK, Factor, read, save
from network import (
    ActionCondition,
    SEED,
    AUX,
    cmd_tensor,
    policy,
    losses,
    encode,
    target,
    future_suffix,
)
from engine import attach, group


@torch.no_grad()
def check_paths(p, head, fork, stats):
    sample = fork["RR"]
    dev = p._device
    m = p._model
    obs, y, cm, ck = encode(p, sample)
    g = torch.Generator(device=dev).manual_seed(SEED)
    xt, tau, _ = target(m, sample, 10, dev, np.random.default_rng(SEED), g)
    cmd = cmd_tensor(sample, stats, 10, dev)

    def run(c, x=xt):
        return future_suffix(m, head, cm, ck, x, tau, c)

    raw = run(cmd)
    later = cmd.clone()
    later[:, 5:] += 1
    later_touch = xt.clone()
    later_touch[:, 1] *= -1
    a = run(later)
    b = run(cmd, later_touch)
    torch.testing.assert_close(a[:, 0], raw[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(b[:, 0], raw[:, 0], rtol=0, atol=0)
    assert torch.isfinite(raw).all()
    report = {
        "later_command_to_5": 0,
        "later_touch_to_5": 0,
        "later_command_to_10": (a[:, 1] - raw[:, 1]).abs().max().item(),
    }
    for key in ["FR", "RF"]:
        swapped = run(cmd_tensor(fork[key], stats, 10, dev))
        report[key + "_max_delta"] = (swapped - raw).abs().max().item()
    if head.mode == "early":
        assert (
            min(report["later_command_to_10"], report["FR_max_delta"], report["RF_max_delta"]) > 0
        )
    else:
        assert max(report.values()) == 0
    return report


def probe(p, stats):
    ds = Factor("train")
    f = ds.four(next(i for i, r in enumerate(ds.forks) if r["h"] == 10))
    short = ds.four(next(i for i, r in enumerate(ds.forks) if r["h"] == 5))
    res = {}
    a = f["RR"]["observation"]
    noise = np.random.default_rng(45).standard_normal((1, 50, 32), dtype=np.float32)
    ref = p.infer_batch([a], noise=noise)
    assert ref.shape == (1, 50, 8) and np.isfinite(ref).all()
    for mode in ("early", "late"):
        torch.manual_seed(1218)
        head, params = attach(p, ActionCondition(mode))
        checks = check_paths(p, head, f, stats)
        for name, s in [("RR10", f["RR"]), ("FF5", short["FF"])]:
            la, lf, arm, jaw = losses(p, head, s, SEED, stats)
            assert (la is None) == (name == "FF5")
            value = AUX * lf + (0 if la is None else la)
            assert torch.isfinite(value)
            value.backward()
            if la is not None:
                missing = [k for k, v in params.items() if v.grad is None]
                assert not missing, missing
            norms = {}
            for part in ("action", "tactile", "head"):
                gs = [
                    x.grad.detach().float().norm()
                    for k, x in params.items()
                    if group(k) == part and x.grad is not None
                ]
                if part == "action" and la is None:
                    assert not gs
                    continue
                norm = torch.stack(gs).norm()
                assert torch.isfinite(norm) and norm > 0
                norms[part] = norm.item()
            assert not any(x.grad is not None for x in p._model.parameters() if not x.requires_grad)
            checks[name] = dict(
                action=None if la is None else la.item(), future=lf.item(), gradient_norm=norms
            )
            for x in params.values():
                x.grad = None
            del la, lf, arm, jaw, value
        p._model.requires_grad_(False)
        np.testing.assert_array_equal(ref, p.infer_batch([a], noise=noise))
        checks["fixed_noise_policy_unchanged"] = True
        res[mode] = checks
        print(mode, checks, flush=True)
        del head, params
        gc.collect()
    return dict(
        device=torch.cuda.get_device_name(),
        results=res,
        updates=0,
        peak_allocated=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    result = probe(policy("cuda:0"), read(WORK / "audit.json"))
    save(WORK / "probe.json", result)
    print("PASS fixed S0 probe", result["peak_allocated"])
