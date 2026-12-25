"""Loopback-only service for a trusted, locally exported S0 checkpoint."""

import asyncio
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scripts.univtac.serve_policy import SimpleTacPolicy, WebsocketPolicyServer
from contract import TASK, handshake, require, save

out = Path(os.environ["RECEIPT"])
ckpt = Path(os.environ["CKPT"])
stage = Path(os.environ["S0_STAGE"])
logging.basicConfig(level=logging.INFO)
if os.environ["MODE"] == "smoke":
    import h5py
    import cv2

    with h5py.File(stage / "train_data/insert_hole/clean/0.hdf5", "r") as f:
        frames = {}
        for name, key in [
            ("head", "observation/head"),
            ("left", "tactile/left_tactile"),
            ("right", "tactile/right_tactile"),
        ]:
            frames[name] = np.stack(
                [
                    cv2.imdecode(
                        np.frombuffer(bytes(f[key + "/rgb"][i]), np.uint8), cv2.IMREAD_COLOR
                    )
                    for i in range(51)
                ]
            )
        np.savez(out / "fixture.npz", joint=f["embodiment/joint"][:51], **frames)

policy = SimpleTacPolicy(
    SimpleNamespace(
        device="cuda",
        num_steps=10,
        checkpoint=str(ckpt),
        task=TASK,
        norm_stats=None,
        tokenizer=os.environ["SIMPLETOUCH_TOKENIZER_PATH"],
        tactile_mode="true",
        tactile_encoder=os.environ["SIMPLETOUCH_T3_PATH"],
    )
)
policy.metadata["session"] = os.environ["SESSION"]
handshake(policy.metadata, ckpt, os.environ["SESSION"])
save(
    out / "server.json",
    dict(
        metadata=policy.metadata,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        model_dtype=str(next(policy._model.parameters()).dtype),
    ),
)


def infer(request):
    # The transport-only fields never enter the observation transform.
    require(request.pop("_session") == os.environ["SESSION"], "wrong session")
    key = request.pop("_fm")
    require(type(key) is int and 0 <= key < 2**63, "bad noise key")
    rng = torch.Generator(device="cuda").manual_seed(key)
    noise = torch.randn(1, 50, 32, device="cuda", generator=rng)
    actions = policy.infer_batch([request], noise=noise)[0]
    return dict(actions=actions, noise=noise.cpu().numpy(), fm_key=key)


policy.infer = infer
asyncio.run(WebsocketPolicyServer(policy, "127.0.0.1", int(os.environ["PORT"])).run())
