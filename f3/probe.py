"""Training-split only. Run the real 18-layer model, no optimizer step."""

import gc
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
from signal_check import check_target
from forecast import forecast
from evaluate import exchange


@torch.no_grad()
def check_paths(p, head, fork, stats):
    sample = fork["RR"]
    dev = p._device
    m = p._model
    obs, z, cm, ck = encode(p, sample["observation"])
    g = torch.Generator(device=dev).manual_seed(SEED)
    xt, tau, _ = target(m, sample, 10, dev, np.random.default_rng(SEED), g)
    cmd = cmd_tensor(sample, stats, 10, dev)

    def run(c, x=xt):
        return future_suffix(m, head, cm, ck, x, tau, c)

    # Observe actual future-token states after every layer, excluding command rows.
    k = 0 if head.mode == "late" else 10

    def trace(c):
        layers = []

        def hook(mod, args, result):
            states = result[0][2]
            assert states.shape[1] == k + 148
            layers.append(states[:, k:].clone())

        handles = [layer.register_forward_hook(hook) for layer in m.llm.layers]
        try:
            out = run(c)
            assert len(layers) == 18
            return out, torch.stack(layers)
        finally:
            for handle in handles:
                handle.remove()

    raw, base = trace(cmd)
    _, swapped = trace(cmd_tensor(fork["FR"], stats, 10, dev))
    layer_delta = (swapped - base).float().abs().flatten(1).amax(1)
    assert torch.isfinite(layer_delta).all()
    assert (layer_delta > 0).all() if head.mode == "early" else (layer_delta == 0).all()
    later = cmd.clone()
    later[:, 5:] += 1
    later_touch = xt.clone()
    later_touch[:, 1] *= -1
    a, changed = trace(later)
    torch.testing.assert_close(changed[:, :, :74], base[:, :, :74], rtol=0, atol=0)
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
    report["arm_layer_max"] = layer_delta.tolist()
    if head.mode == "early":
        with torch.enable_grad():
            c = cmd.detach().clone().requires_grad_(True)
            grad = torch.autograd.grad(run(c)[:, 0].square().mean(), c)[0]
            assert torch.isfinite(grad).all() and grad[:, :5].abs().sum() > 0
            assert torch.count_nonzero(grad[:, 5:]) == 0
            report["h5_command_grad_by_step"] = grad.norm(dim=-1)[0].tolist()
    return report


def probe(p, stats):
    ds = Factor("train")
    index = next(i for i, r in enumerate(ds.forks) if r["h"] == 10)
    f = ds.four(index)
    short = ds.four(next(i for i, r in enumerate(ds.forks) if r["h"] == 5))
    check_target(p, f["RR"])
    check_target(p, short["FF"])
    res = {}
    a = f["RR"]["observation"]
    noise = np.random.default_rng(45).standard_normal((1, 50, 32), dtype=np.float32)
    ref = p.infer_batch([a], noise=noise)
    assert ref.shape == (1, 50, 8) and np.isfinite(ref).all()
    for mode in ("early", "late", "time"):
        torch.manual_seed(1218)
        head, params = attach(p, ActionCondition(mode))
        checks = check_paths(p, head, f, stats)
        checks["pure_noise_rows"] = len(list(forecast(p, head, ds, index, stats)))
        checks["exchange_rows"] = len(list(exchange(p, head, ds, index, stats)))
        assert checks["pure_noise_rows"] == checks["exchange_rows"] == 8
        for name, s in [("RR10", f["RR"]), ("FF5", short["FF"])]:
            la, lf, arm, jaw = losses(p, head, s, SEED, stats)
            assert (la is None) == (name == "FF5")
            value = AUX * lf + (0 if la is None else la)
            assert torch.isfinite(value)
            if la is not None:
                # The only transfer path is through shared weights. A command
                # shortcut from the auxiliary head into policy loss must fail.
                w = p._model.tactile_expert_in_proj.weight
                ga, *shortcut = torch.autograd.grad(
                    la, [w, *head.parameters()], retain_graph=True, allow_unused=True
                )
                assert all(t is None for t in shortcut)
                gf = torch.autograd.grad(lf, w, retain_graph=True)[0]
                assert min(ga.float().norm(), gf.float().norm()) > 0
                checks["shared_projection"] = {
                    "action_norm": ga.float().norm().item(),
                    "future_norm": gf.float().norm().item(),
                    "cosine": torch.nn.functional.cosine_similarity(
                        ga.float().flatten(), gf.float().flatten(), dim=0
                    ).item(),
                    "action_to_aux_head": False,
                }
                del ga, gf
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
        same_pixels_t3_max_error=0,
        updates=0,
        peak_allocated=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    result = probe(policy("cuda:0"), read(WORK / "audit.json"))
    save(WORK / "probe.json", result)
    print("PASS fixed S0 probe", result["peak_allocated"])
