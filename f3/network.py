"""F3 modifies only the training-time future-touch suffix of SimpleTouch Fast."""

from types import SimpleNamespace
import torch
from torch import nn
import numpy as np
from audit import BASE, CKPT, condition
from scripts.univtac import serve_policy as st
from rlinf.models.embodiment.openpi_pytorch.pi0_model import model
from rlinf.models.embodiment.openpi_pytorch.pi0_model.t3_tactile_encoder import (
    pool_t3_spatial_tokens,
)

SEED = 19122026
LR = 1e-5
AUX = 0.01
MODES = ("late", "early")


def policy(device):
    p = st.SimpleTacPolicy(
        SimpleNamespace(
            device=device,
            num_steps=10,
            checkpoint=str(CKPT),
            task="insert_hole",
            norm_stats=None,
            tokenizer=str(BASE / "assets/tokenizer.model"),
            tactile_mode="true",
            tactile_encoder=str(BASE / "assets/t3_large"),
        )
    )
    m = p._model
    assert p.metadata["tactile_preprocess"]["profile_id"] == "s0_isaac51_insert_hole_rgb_v1"
    assert (
        m.tactile_encoder_frozen
        and m.tactile_expert_enabled
        and m.tactile_expert_wam_mode == "fast"
    )
    assert p._camera_type == "head" and m.action_horizon == 50 and len(m.llm.layers) == 18
    return p


class ActionCondition(nn.Module):
    """Early uses an ordered token per command. Late reproduces prefix FiLM."""

    def __init__(self, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        if mode == "early":
            self.net = nn.Sequential(nn.Linear(9, 281), nn.SiLU(), nn.Linear(281, 1024))
        else:
            self.net = nn.Sequential(nn.Linear(401, 64), nn.SiLU(), nn.Linear(64, 4096))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        self.size = sum(p.numel() for p in self.parameters())

    def forward(self, cmd):
        b, h, d = cmd.shape
        assert h in (5, 10) and d == 8
        step = torch.arange(1, h + 1, device=cmd.device)
        if self.mode == "early":
            t = (step.float() / 50)[None, :, None].expand(b, -1, -1)
            return self.net(torch.cat([cmd, t], -1))
        # Each horizon uses exactly the first 5*k commands; the tail is zero.
        ends = step[4::5]
        keep = step[None, :] <= ends[:, None]
        x = cmd[:, None] * keep[None, :, :, None]
        x = nn.functional.pad(x, (0, 0, 0, 50 - h)).flatten(2)
        t = (ends.float() / 50)[None, :, None].expand(b, -1, -1)
        return self.net(torch.cat((x, t), -1)).reshape(b, h // 5, 2, 2, 1, 1024).unbind(2)


def layout(context, h, early):
    """Rows are queries, columns are [clean cache | commands | noisy futures].
    Block any path through later horizons, including multi-layer relay paths.
    Reserve the same 10 RoPE positions for commands even in the control.
    """
    assert h in (5, 10) and context.dtype == torch.bool
    dev = context.device
    tick = torch.arange(1, h + 1, device=dev)
    horizons = tick[4::5].repeat_interleave(74)
    k = h if early else 0
    nf = horizons.numel()
    access = torch.zeros((nf + k, nf + k), device=dev, dtype=torch.bool)
    access[k:, k:] = horizons[:, None] >= horizons[None, :]
    if early:
        access[:k, :k] = tick[:, None] >= tick[None, :]
        access[k:, :k] = horizons[:, None] >= tick[None, :]
    mask = torch.cat(
        (context[:, None, :].expand(-1, nf + k, -1), access[None].expand(context.size(0), -1, -1)),
        -1,
    )
    positions = (
        context.sum(-1, keepdim=True)
        + torch.cat((tick[:k] - 1, 10 + torch.arange(nf, device=dev)))[None]
    )
    return mask, positions


def future_suffix(m, head, context, cache, xt, tau, cmd):
    """Only this suffix consumes actual commands. Its K/V never reaches the action head."""
    h = cmd.shape[1]
    assert xt.shape == (cmd.shape[0], h // 5, 2, 37, 1024)
    early = head.mode == "early"
    mask, pos = layout(context, h, early)
    v = m._embed_tactile_expert_future_tokens(xt.to(m.embed_dtype))
    c = head(cmd)
    if early:
        v = torch.cat([c.to(v.dtype), v], 1)
    cond = m._embed_tactile_expert_time(tau)
    out, _ = m.llm(
        [None, None, v],
        positions=pos,
        mask=mask,
        kv_cache=cache,
        adarms_cond=[None, None, cond],
        attention_backend="sdpa",
    )
    hidden = out[2][:, h if early else 0 :]
    vel = m.tactile_expert_out_proj(hidden.reshape(*xt.shape[:-1], -1)).float()
    if not early:
        gain, bias = c
        vel = vel * (1 + gain) + bias
    return vel


def inputs(p, sample):
    raw = sample["observation"]
    valid = sample["command_valid"]
    y = sample["executed"].copy()
    y[~valid] = raw["observation/state"]
    key = "observation/head_rgb"
    x = p._transform(
        {
            **raw,
            key: st.apply_head_image_mode(raw[key], task="insert_hole", mode="sensor"),
            "actions": y,
        }
    )
    a = x.pop("actions")
    assert a.shape == (50, 32) and np.isfinite(a).all()
    np.testing.assert_allclose(
        p._transform.unnormalize_actions(a.copy(), raw["observation/state"]), y, atol=2e-6, rtol=0
    )
    a[~valid] = 0
    obs = st.collate_univtac_observations([x])
    obs = model.preprocess_observation(st._move_observation(obs, p._device), train=False)
    return obs, torch.as_tensor(a[None], device=p._device, dtype=torch.float32)


def draw_time(rng, device, dtype=torch.float32):
    return torch.tensor([rng.beta(1.5, 1) * 0.999 + 0.001], device=device, dtype=dtype)


def encode(p, sample):
    m = p._model
    with torch.no_grad():
        obs, a = inputs(p, sample)
        z = m.encode_policy_tactile(obs)
        _, mask, pk = m.build_prefix_cache(obs)
    cm, ck = m.build_tactile_expert_cache(obs, z, mask, pk)
    return obs, a, cm, ck


@torch.no_grad()
def target(m, sample, h, dev, rng, g):
    n = h // 5
    assert sample["future_valid"][:n].all()
    images = (
        torch.as_tensor(sample["future_rgb"][:n], device=dev).float().permute(0, 1, 4, 2, 3)
        / 255.0
        * 2.0
        - 1.0
    )
    tok = m.tactile_encoder(images, return_all_tokens=True)
    pooled = pool_t3_spatial_tokens(tok, pool_grid=6)
    future = m.normalize_tactile_expert_future(pooled.float())[None]
    eps = torch.randn((1, 10, 2, 37, 1024), device=dev, generator=g)[:, :n]
    tau = draw_time(rng, dev)
    return (1 - tau) * future + tau * eps, tau, eps - future


def cmd_tensor(sample, stats, h, dev):
    return torch.as_tensor(condition(sample, stats, h)[None], device=dev)


def flow_loss(m, v, y):
    # Invalid horizons are removed before attention, never padded into the loss.
    mask = torch.ones((y.shape[0], y.shape[1] * 74), dtype=torch.bool, device=y.device)
    return m._multi_horizon_tactile_flow_loss(v, y, mask)


def losses(p, head, sample, nonce, stats):
    m = p._model
    dev = p._device
    rng = np.random.default_rng(nonce)
    g = torch.Generator(device=dev).manual_seed(nonce)
    obs, y, cm, ck = encode(p, sample)
    h = int(sample["command_valid"].sum())
    la = arm = jaw = None
    if sample["imitation_mask"].any():
        assert np.array_equal(sample["imitation_mask"], sample["command_valid"])
        eps = torch.randn(y.shape, device=dev, dtype=m.embed_dtype, generator=g)
        tau = draw_time(rng, dev, m.embed_dtype)
        y = y.to(m.embed_dtype)
        xt = tau * eps + (1 - tau) * y
        xt[:, h:] = eps[:, h:]
        v = m.velocity_from_suffix(m.run_suffix(obs, xt, tau, ck, cm))
        err = (v[:, :h, :8].float() - (eps - y)[:, :h, :8].float()).square()
        arm = err[:, :, :7].mean()
        jaw = err[:, :, 7].mean()
        la = (7 * arm + stats["jaw_weight"] * jaw) / 8
    xt, tau, tgt = target(m, sample, h, dev, rng, g)
    pred = future_suffix(m, head, cm, ck, xt, tau, cmd_tensor(sample, stats, h, dev))
    return la, flow_loss(m, pred, tgt), arm, jaw
