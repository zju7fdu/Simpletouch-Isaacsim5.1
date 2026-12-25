"""H1R client. Only hold or eval imports AppLauncher and creates a task."""

import importlib.metadata as md
import importlib.util
import inspect
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from contract import PROTOCOL, TASK, handshake, read_plan, require, save

stage = Path(os.environ["S0_STAGE"])
src = stage / "src"
root = Path(os.environ["U"])
out = Path(os.environ["RECEIPT"])
mode = os.environ["MODE"]
session = os.environ["SESSION"]
sys.path[:0] = [str(src / "packages/openpi-client/src"), str(root)]
import numpy as np
import torch
import websockets.sync.client
from openpi_client import msgpack_numpy, websocket_client_policy as ws
from loop import rollout, run_plan


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


adapter = load("s0_plugin", src / "examples/UniVTAC/plugin/policy/SimpleTac/deploy_policy.py")


def check():
    # Avoid importing envs.utils.__init__ (loads simulator modules before Kit).
    parser = load("config_51", root / "envs/utils/env_parser.py")
    config, _ = parser.load_task_config("demo", ["env_settings.frequencies.video=0"])
    clock = parser.timing_plan(config, "eval")
    require(
        (clock.physical_hz, clock.eval_hz, clock.decimation, clock.render_hz) == (120, 60, 2, 60),
        "wrong H1R timing",
    )
    require(
        config.env_settings.sensor_type == "gsmini" and not config.replay_settings.force_action,
        "sensor/force mismatch",
    )
    versions = {k: md.version(k) for k in ["isaacsim", "isaaclab", "torch", "numpy"]}
    require(versions["isaacsim"] == "5.1.0.0", "Isaac Sim 5.1 required")
    save(
        out / "check.json",
        dict(
            protocol=PROTOCOL,
            versions=versions,
            timing=asdict(clock),
            local_offline=(mode == "check"),
            python=sys.executable,
            source=str(root),
            plugin=str(adapter.__file__),
            websocket=websockets.__version__,
            simulator_launched=False,
        ),
    )


class LocalClient(ws.WebsocketClientPolicy):
    def _wait_for_server(self):
        deadline = time.monotonic() + 30
        while True:
            try:
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    open_timeout=5,
                    ping_timeout=None,
                    proxy=None,
                )
                return conn, msgpack_numpy.unpackb(conn.recv(timeout=10))
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.25)

    def infer(self, request):
        self._ws.send(self._packer.pack(request))
        response = self._ws.recv(timeout=180)
        if isinstance(response, str):
            raise RuntimeError(response)
        return msgpack_numpy.unpackb(response)


class Fixture:
    device = "cpu"
    instruction = "Empty"
    cfg = SimpleNamespace(step_lim=300, decimation=2)
    eval_success = False
    take_action_cnt = _physics_step_count = 0

    def __init__(self):
        with np.load(out / "fixture.npz") as f:
            self.frames = dict(f)
        self.sent = []

    def _get_observations(self):
        i = self.take_action_cnt
        return {
            "embodiment": {"joint": self.frames["joint"][i]},
            "observation": {"head": {"rgb": self.frames["head"][i]}},
            "tactile": {k + "_tactile": {"rgb": self.frames[k][i]} for k in ["left", "right"]},
        }

    def take_action(self, action, action_type, force=False):
        require(action_type == "qpos" and force is False, "wrong execution mode")
        self.sent.append(action.numpy().copy())
        self.take_action_cnt += 1
        self._physics_step_count += 2

    def check_early_stop(self):
        return False


def smoke(policy):
    fixture = Fixture()
    row = rollout(fixture, policy, out, 0, 0, session, fixture=True)
    require(row["queries"] == [0, 25, 50] and row["commands"] == 51, "H25 failed")
    jumps = []
    for s in row["queries"]:
        with (
            np.load(out / f"input_{s:03d}.npz") as inp,
            np.load(out / f"output_{s:03d}.npz") as res,
        ):
            for name, field in [
                ("head", "head_rgb"),
                ("left", "left_tactile_rgb"),
                ("right", "right_tactile_rgb"),
            ]:
                np.testing.assert_array_equal(inp["observation/" + field], fixture.frames[name][s])
            q = fixture.frames["joint"][s, :8].astype(np.float32)
            np.testing.assert_array_equal(inp["observation/state"], q)
            count = min(51 - s, 25)
            np.testing.assert_array_equal(fixture.sent[s : s + count], res["actions"][:count])
            jumps.append(((res["actions"][0] - q) * 1000).tolist())
    save(
        out / "smoke.json",
        dict(
            **row,
            source="training slot 0, frames 0..50",
            closed_loop=False,
            arm_mrad_finger_mm=jumps,
            actual_physics_ticks=None,
            sent_matches_prefix=True,
        ),
    )


import hashlib
import telemetry
from reset_trace import reset_once
from tactile_time import verify


def holding(task):
    task.mode = "eval"
    reset_once(task, 0, out)
    verify(task)
    previous = None
    steps = []
    for i in range(4):
        tick = int(task._physics_step_count)
        obs = task._get_observations()
        require(
            int(task._physics_step_count) == tick == task._last_render_physics_step, "read/render"
        )
        before = telemetry.frames(task)
        telemetry.check_consumed(previous, before)
        previous = before
        uipc = int(task.uipc_sim.world.frame())
        require(set(before) == {"head", "wrist", "left_tactile", "right_tactile"}, "sensor routes")
        imgs = {k: obs["observation"][k]["rgb"] for k in ["head", "wrist"]}
        for side in ["left", "right"]:
            keys = [key for key in (side + "_gsmini", side + "_tactile") if key in obs["tactile"]]
            require(len(keys) == 1, "tactile routing")
            imgs[side] = obs["tactile"][keys[0]]["rgb"]
        stats = {}
        for name, im in imgs.items():
            a = adapter._to_rgb_uint8(im)
            require(
                a.shape == ((270, 480, 3) if name in ("head", "wrist") else (240, 320, 3))
                and a.dtype == np.uint8
                and np.ptp(a) > 0,
                "missing image " + name,
            )
            stats[name] = dict(
                shape=list(a.shape),
                sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                std=float(a.std()),
                minimum=int(a.min()),
                maximum=int(a.max()),
            )
        q = adapter.Policy._qpos(obs).copy()
        if not i:
            goal = q.copy()
        require(getattr(task, "command_force_override", None) is None, "force override")
        task.take_action(torch.as_tensor(goal, device=task.device), action_type="qpos")
        require(
            int(task._physics_step_count) == tick + 2 and task.take_action_cnt == i + 1, "clock"
        )
        verify(task)
        steps.append(
            dict(
                step=i,
                q=q.tolist(),
                tick_start=tick,
                tick_end=tick + 2,
                images=stats,
                **telemetry.capture(task, before, uipc, goal),
            )
        )
        require(not task.eval_success and not task.check_early_stop(), "hold terminated")
    task.clean_cache()
    return dict(seed=0, steps=steps, controller="hold first measured qpos", formal=False)


def live(policy):
    if mode == "eval":
        plan = read_plan(os.environ["PLAN"], os.environ["DIGEST"], os.environ["MODEL_SHA"])
    os.chdir(root)
    sys.path[:0] = [
        str(root / "third_party/TacEx/source" / n) for n in ("tacex", "tacex_assets", "tacex_uipc")
    ]
    from isaaclab.app import AppLauncher

    require(
        Path(inspect.getfile(AppLauncher))
        .resolve()
        .is_relative_to(Path(os.environ["LAB_SRC"]).resolve()),
        "unexpected Isaac Lab import",
    )
    app = AppLauncher(headless=True, enable_cameras=True, fast_shutdown=False).app
    task = None
    try:
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("omni.ui")
        from envs.utils.env_parser import build_task_env_cfg, load_task_config

        cfg, _ = load_task_config("demo", ["env_settings.frequencies.video=0"])
        mod, params, clock, _ = build_task_env_cfg(
            TASK, cfg, "demo", "eval", device="cuda:0", save_dir=out / "native"
        )
        require(
            Path(mod.__file__).resolve() == root / "envs/insert_hole.py", "unexpected environment"
        )
        require(
            (params.arm_stiffness, params.arm_damping, params.step_lim, params.decimation)
            == (1250000, 2500, 300, 2),
            "unexpected controller",
        )
        require(
            clock.physical_hz == 120 and clock.eval_hz == clock.render_hz == 60, "wrong frequency"
        )
        params.reset_time_limit = 600  # same as historical H1R PORT, separate from action limit
        task = mod.Task(params, mode="eval")
        require(task.save_root.resolve() == out / "native", "wrong output path")
        require(abs(float(task.physics_dt) - 1 / 120) < 1e-9, "physics dt drift")
        require(
            inspect.signature(task.take_action).parameters["force"].default is False,
            "force default",
        )
        require(
            Path(inspect.getfile(task.take_action)).resolve() == root / "envs/_base_task.py",
            "wrong controller import",
        )
        torch.set_grad_enabled(False)
        from tactile_time import promote, verify

        timers = promote(task)
        save(
            out / "live.json",
            dict(
                tactile_timers=timers,
                protocol_revision="tactile-fp64-1224",
                prefix_length=0,
                timing=asdict(clock),
                task=mod.__file__,
                reset_timeout=600,
                device=torch.cuda.get_device_name(),
                arm_pd=[params.arm_stiffness, params.arm_damping],
                joints=list(task._robot_manager.robot.joint_names),
                simulator_launched=True,
            ),
        )
        if mode == "hold":
            result = holding(task)
        else:
            result = run_plan(task, policy, out, plan, session, check_reset=verify)
    finally:
        try:
            if task is not None:
                task.close()
        finally:
            app.close()
    save(out / (mode + ".json"), result)


if __name__ == "__main__":
    check()
    if mode == "hold":
        live(None)
    elif mode != "check":
        ws.WebsocketClientPolicy = LocalClient
        policy = adapter.Policy(
            dict(
                host="127.0.0.1",
                port=int(os.environ["PORT"]),
                task_name=TASK,
                use_tactile=True,
                execution_horizon=25,
                temporal_ensemble=False,
            )
        )
        try:
            handshake(policy.client.get_server_metadata(), Path(os.environ["CKPT"]), session)
            require(policy.execution_horizon == 25 and policy.use_tactile, "plugin config")
            {"smoke": smoke, "eval": live}[mode](policy)
        finally:
            policy.close()
