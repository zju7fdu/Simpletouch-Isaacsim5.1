"""Training data only. Compare the T3 distance for swapped vs repeated physical commands."""

import zipfile
import torch
import numpy as np
from audit import WORK, save
from factor_data import Factor, ROOT
from joint_data import js, sample
from network import policy, true_latents, observation, pool_t3_spatial_tokens
from report import paired


@torch.no_grad()
def check_target(p, baseline):
    # Verify current-policy and target paths on identical left/right frames.
    raw = baseline["observation"]
    current = p._model.encode_policy_tactile(observation(p, raw))
    latent = p._model.normalize_tactile_expert_future(
        pool_t3_spatial_tokens(current, pool_grid=6).float()
    )
    rgb = np.stack([raw["observation/" + v + "_tactile_rgb"] for v in ("left", "right")])
    same = dict(future_rgb=np.stack((rgb, rgb)), future_valid=np.array([True, True]))
    one = true_latents(p._model, same, 5, p._device)
    two = true_latents(p._model, same, 10, p._device)
    for frame in (one[:, 0], two[:, 0], two[:, 1]):
        torch.testing.assert_close(frame, latent, rtol=0, atol=0)


@torch.no_grad()
def measure(p):
    ds = Factor("train")
    rows = []
    for i, r in enumerate(ds.forks):
        cells = ds.four(i)
        h = r["h"]
        with zipfile.ZipFile(ROOT / (r["key"] + ".zip")) as z:
            m = js(z, "info")
            src = m["spec"]["repeat"]
            seq = js(z, "repeat/steps")
            assert m["segments"]["repeat"]["clock"] and seq[0]["image_sha"] == m["packet"]
            assert m["segments"]["repeat"]["command_hash"] == m["segments"][src]["command_hash"]
            repeat = sample(z, dict(seg="repeat", n=h, t=r["t"], teacher=False), seq[: h + 1], m)
        baseline = cells[src]
        assert np.array_equal(repeat["executed"], baseline["executed"])
        for k, v in baseline["observation"].items():
            assert np.array_equal(v, repeat["observation"][k])
        flip = {"R": "F", "F": "R"}
        other = dict(
            repeat=repeat, arm=cells[flip[src[0]] + src[1]], jaw=cells[src[0] + flip[src[1]]]
        )
        target = lambda s: true_latents(p._model, s, h, p._device)
        y = target(baseline)
        if i == 0:
            check_target(p, baseline)
        distances = {
            k: (target(s) - y).double().square().mean((-1, -2, -3))[0].tolist()
            for k, s in other.items()
        }
        for j in range(h // 5):
            vals = {k: v[j] for k, v in distances.items()}
            rows.append(
                dict(
                    id=r["root"],
                    key=r["key"],
                    h=5 * (j + 1),
                    src=src,
                    **vals,
                    arm_adv=vals["arm"] - vals["repeat"],
                    jaw_adv=vals["jaw"] - vals["repeat"],
                )
            )
    out = {}
    for h, n in [(5, 86), (10, 75)]:
        part = [r for r in rows if r["h"] == h]
        assert len(part) == n
        out[str(h)] = {k: paired(part, k) for k in ("arm", "jaw", "repeat", "arm_adv", "jaw_adv")}
        print(
            h,
            n,
            "arm > repeat",
            sum(r["arm_adv"] > 0 for r in part),
            "jaw > repeat",
            sum(r["jaw_adv"] > 0 for r in part),
            "root mean MSE",
            {k: v["root_mean"] for k, v in out[str(h)].items()},
        )
    save(WORK / "signal.json", dict(split="train", updates=0, rows=rows, summary=out))


if __name__ == "__main__":
    measure(policy("cuda:0"))
