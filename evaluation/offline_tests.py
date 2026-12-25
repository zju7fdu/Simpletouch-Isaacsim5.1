"""Exercise pinned H1R methods without importing Kit or creating a scene."""

import ast
import hashlib
import json
import logging
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Literal
from unittest.mock import patch

import numpy as np
import torch
import driver
from contract import PROTOCOL, read_plan, handshake, save
from loop import run_plan

WEIGHT = "a" * 64


def methods(file, name, selected):
    source = driver.root / "envs" / file
    cls = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in selected]
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), globals(), scope)
    return type(name, (), {k: scope[k] for k in selected})


Base = methods(
    "_base_task.py", "BaseTask", ["take_action", "_take_action", "_configured_decimation"]
)
Hole = methods("insert_hole.py", "Task", ["check_success", "check_early_stop"])


class Pose(np.ndarray):
    def to_transformation_matrix(self):
        return np.diag([1.0, 1.0, self[3], 1.0])


class StandIn(Base, Hole):
    device = "cpu"
    physics_dt = 1 / 120
    logger = logging.getLogger("unit")
    bad = False
    trigger = "timeout"
    instruction = "Empty"

    def reset(self, seed, instructions):
        self.cfg = NS(step_lim=300, decimation=2, seed=seed)
        self.take_action_cnt = self._physics_step_count = self._last_render_physics_step = 0
        self.plan_success, self.eval_success = True, False
        self.target_pose = object()
        self.origin_inhand_pose = np.zeros(3)
        self.metadata = {}
        self._active_decimation = 1
        self.slip = 0.0
        self.rel = np.array([0.0, 0.0, -0.04, 1.0]).view(Pose)
        self.prism = NS(
            get_pose=lambda: NS(
                rebase=lambda ref: (
                    self.rel if ref is self.target_pose else np.array([0, 0, self.slip])
                )
            )
        )
        self.uipc_sim = NS(world=NS(frame=lambda: self._physics_step_count))
        self.cam = NS(
            _frame=np.zeros(1), _timestamp=np.zeros(1), _timestamp_last_update=np.zeros(1)
        )
        self._camera_manager = NS(cameras={"head": self.cam})
        self._tactile_manager = NS(tactiles={})
        self.goal = torch.zeros(9)
        robot = NS(
            _data=NS(joint_pos_target=self.goal),
            _joint_pos_target_sim=self.goal,
            data=NS(joint_pos=self.goal),
        )
        self._robot_manager = NS(
            get_gripper_center_pose=lambda: None,
            robot=robot,
            set_arm=self.arm,
            set_gripper=self.grip,
        )

    def arm(self, value, force):
        if force:
            raise RuntimeError("PD bypass")
        self.goal[:7] = value

    def grip(self, value, force):
        if force:
            raise RuntimeError("PD bypass")
        self.goal[7:] = value

    def _step(self, is_save):
        self._physics_step_count += 1 if self.bad else self._active_decimation
        self._last_render_physics_step = self._physics_step_count
        self.cam._frame += 1
        self.cam._timestamp += 2 / 120
        self.cam._timestamp_last_update += 2 / 120
        if self.trigger == "success" and self.take_action_cnt == 26:
            self.rel[2] = -0.041
        if self.trigger == "early":
            self.slip = 0.041

    def _get_observations(self):
        pad = np.zeros((240, 320, 3), dtype=np.uint8)
        return dict(
            embodiment=dict(joint=self.goal),
            observation={"head": dict(rgb=np.zeros((270, 480, 3), np.uint8))},
            tactile={"left_gsmini": dict(rgb=pad), "right_gsmini": dict(rgb=pad)},
        )

    def clean_cache(self, result):
        pass


class Client:
    def __init__(self, *args):
        pass

    def get_server_metadata(self):
        return dict(task="insert_hole", use_tactile=True, action_horizon=50, camera_type="head")

    def infer(self, packet):
        return dict(
            actions=np.arange(400, dtype=np.float32).reshape(50, 8) / 10000,
            noise=np.zeros((1, 50, 32), np.float32),
            fm_key=packet["_fm"],
        )


class Test(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = Path(d.name)
        self.task = StandIn()
        with patch.object(driver.ws, "WebsocketClientPolicy", Client):
            self.policy = driver.adapter.Policy(
                dict(task_name="insert_hole", execution_horizon=25, use_tactile=True)
            )
        self.plan = dict(protocol=PROTOCOL, checkpoint_sha256=WEIGHT, seeds=[1, 2], fm_seed=0)

    def execute(self):
        return run_plan(self.task, self.policy, self.out, self.plan, "offline")

    def test_success_and_cache_reset(self):
        self.task.trigger = "success"
        result = self.execute()
        self.assertEqual(result["success_rate"], 1.0)
        for row in result["episodes"]:
            self.assertEqual((row["commands"], row["queries"]), (26, [0, 25]))

    def test_early(self):
        self.task.trigger = "early"
        self.assertEqual(self.execute()["episodes"][0]["outcome"], "early_stop")

    def test_cap(self):
        self.plan["seeds"] = [1]
        row = self.execute()["episodes"][0]
        self.assertEqual(
            (row["outcome"], row["commands"], row["queries"]),
            ("timeout", 300, list(range(0, 300, 25))),
        )

    def test_clock_and_denominator(self):
        self.task.bad = True
        with self.assertRaisesRegex(ValueError, "clock drift"):
            self.execute()
        r = json.loads((self.out / "progress.json").read_text())
        self.assertEqual(
            (r["planned"], r["errors"], r["remaining"], r["success_rate"]), (2, 1, [2], None)
        )

    def test_force(self):
        self.task.command_force_override = True
        with self.assertRaisesRegex(ValueError, "force override"):
            self.execute()

    def test_native_boundaries(self):
        t = self.task
        t.reset(1, [])
        t.rel[2] = -0.041
        self.assertTrue(t.check_success())
        for k, v in enumerate([0.01, -0.01, -0.04, 0.99]):
            prior, t.rel[k] = t.rel[k], v
            self.assertFalse(t.check_success())
            t.rel[k] = prior
        t.slip = 0.04
        self.assertFalse(t.check_success())
        self.assertFalse(t.check_early_stop())

    def test_plan(self):
        p = self.out / "plan.json"
        for ids in [[], [1, 1], [True], [18261201], [51224045]]:
            save(p, dict(self.plan, seeds=ids))
            with self.assertRaises(ValueError):
                read_plan(p, hashlib.sha256(p.read_bytes()).hexdigest(), WEIGHT)
        save(p, self.plan)
        with self.assertRaises(ValueError):
            read_plan(p, "0" * 64, WEIGHT)
        self.assertEqual(
            read_plan(p, hashlib.sha256(p.read_bytes()).hexdigest(), WEIGHT), self.plan
        )

    def test_wrong_server(self):
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            handshake(Client().get_server_metadata(), self.out, "offline")


def lab_class(path, clsname, selected):
    source = Path(driver.os.environ["LAB_SRC"]) / path
    cls = next(
        c
        for c in ast.parse(source.read_text()).body
        if isinstance(c, ast.ClassDef) and c.name == clsname
    )
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in selected]
    scope = {}
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]),
            str(source),
            "exec",
            flags=__import__("__future__").annotations.compiler_flag,
        ),
        globals(),
        scope,
    )
    return type(clsname, (), {k: scope[k] for k in selected})


Sensor = lab_class("sensors/sensor_base.py", "SensorBase", ["update", "_update_outdated_buffers"])
Camera = lab_class("sensors/camera/camera.py", "Camera", ["data"])
Tile = lab_class("sensors/camera/tiled_camera.py", "TiledCamera", ["_update_buffers_impl"])
Scene = lab_class("scene/interactive_scene.py", "InteractiveScene", ["update"])
Manager = methods("sensors/camera.py", "CameraManager", ["get_observations"])


class LazyCam(Sensor, Camera, Tile):
    def __init__(self):
        self._frame = torch.zeros(1, dtype=torch.long)
        self._timestamp = torch.zeros(1)
        self._timestamp_last_update = torch.zeros(1)
        self._is_outdated = torch.ones(1, dtype=torch.bool)
        self._is_visualizing = False
        self.cfg = NS(update_period=1 / 120, history_length=0, update_latest_camera_pose=False)
        self._annotators = {}
        self._data = NS(output={"rgb": torch.zeros((1, 270, 480, 3), dtype=torch.uint8)})


class LazyTask(StandIn):
    skip_read = False
    duplicate = False

    def reset(self, seed, instructions):
        super().reset(seed, instructions)
        self.lazy = LazyCam()
        self._camera_manager = Manager()
        self._camera_manager.cameras = {"head": self.lazy}
        self.scene = Scene()
        self.scene.cfg = NS(lazy_sensor_update=True)
        self.scene._sensors = {"head": self.lazy}
        for name in (
            "_articulations",
            "_deformable_objects",
            "_rigid_objects",
            "_rigid_object_collections",
            "_surface_grippers",
        ):
            setattr(self.scene, name, {})
        self.reads = 0

    def _step(self, is_save):
        super()._step(is_save)
        self.scene.update(2 / 120)

    def _get_observations(self):
        obs = super()._get_observations()
        self.reads += 1
        if not self.skip_read or self.reads == 1:
            obs["observation"] = self._camera_manager.get_observations(["rgb"])
        if self.duplicate and self.reads == 2:
            self.lazy._frame += 1
        return obs


class ClockTest(unittest.TestCase):
    setUp = Test.setUp
    execute = Test.execute

    def test_old_capture_reproduces(self):
        import telemetry

        t = LazyTask()
        t.reset(1, [])
        t._get_observations()
        before = telemetry.frames(t)
        t.take_action(torch.zeros(8), action_type="qpos")
        with self.assertRaisesRegex(ValueError, "sensor clock drift head"):
            telemetry.check_delta("head", before["head"], telemetry.frames(t)["head"])
        pending = telemetry.frames(t)
        t._get_observations()
        after = telemetry.frames(t)
        print("Isolated lazy head before, pending, consumed", before, pending, after)
        self.assertEqual(
            [before["head"]["frame"], pending["head"]["frame"], after["head"]["frame"]], [1, 1, 2]
        )
        telemetry.check_consumed(before, after)

    def test_native_lazy_300(self):
        self.task = LazyTask()
        self.plan["seeds"] = [1]
        result = self.execute()
        self.assertEqual(result["episodes"][0]["commands"], 300)
        self.assertEqual(self.task.reads, 300)
        self.assertEqual(int(self.task.lazy._frame.item()), 300)
        rows = [json.loads(s) for s in (self.out / "1/commands.jsonl").read_text().splitlines()]
        self.assertTrue(all(r["pending_read"] == ["head"] for r in rows))

    def test_stale_read_stops_before_next_command(self):
        self.task = LazyTask()
        self.task.skip_read = True
        with self.assertRaisesRegex(ValueError, "stale sensor at consumption head"):
            self.execute()
        self.assertEqual(self.task.take_action_cnt, 1)
        self.assertTrue((self.out / "1/clock_error.json").is_file())

    def test_duplicate_frame_stops(self):
        self.task = LazyTask()
        self.task.duplicate = True
        with self.assertRaisesRegex(ValueError, "sensor clock drift head"):
            self.execute()
        self.assertEqual(self.task.take_action_cnt, 1)

    def test_suffix_preserves_prior_and_fm(self):
        self.task = LazyTask()
        self.task.trigger = "early"
        self.plan["fm_seed"] = 1224
        result = run_plan(
            self.task,
            self.policy,
            self.out,
            self.plan,
            "offline",
            prior_results=[dict(seed=1, outcome="error")],
        )
        self.assertEqual(
            (result["planned"], result["completed"], result["errors"], result["success_rate"]),
            (2, 1, 1, None),
        )
        self.assertFalse((self.out / "1").exists())
        with np.load(self.out / "2/input_000.npz") as f:
            self.assertEqual(int(f["fm_key"]), (1224 << 32) + 12)


class MockGel(LazyCam):
    """Only the counter and camera handoff from GelSightSensor, no renderer."""

    def __init__(self):
        super().__init__()
        self.camera = LazyCam()
        self.camera._timestamp = self._timestamp

    def _update_buffers_impl(self, env_ids):
        self._frame[env_ids] += 1
        self.camera._timestamp = self._timestamp
        self.camera.update(dt=0, force_recompute=True)


class PrecisionTest(unittest.TestCase):
    def pads(self, precise):
        from tactile_time import promote

        pads = {s: NS(sensor=MockGel()) for s in ("left_tactile", "right_tactile")}
        task = NS(_tactile_manager=NS(tactiles=pads))
        if precise:
            self.assertEqual(len(promote(task)), 8)
        for pad in pads.values():
            self.assertIs(pad.sensor.camera._timestamp, pad.sensor._timestamp)
        return task

    def test_boundaries_and_long_horizon(self):
        from tactile_time import verify

        for base in (63, 64, 71.01972961425781, 128, 256, 512, 1024, 2048, 4096):
            task = self.pads(True)
            for pad in task._tactile_manager.tactiles.values():
                gel = pad.sensor
                gel._timestamp.fill_(base)
                gel._timestamp_last_update.fill_(base)
                gel.camera._timestamp_last_update.fill_(base)
                for ticks in [1, 1, 2] * 12:
                    n = gel.camera._frame.item()
                    gel.update(ticks / 120, force_recompute=True)
                    self.assertEqual(gel.camera._frame.item(), n + 1)
                    self.assertEqual(
                        gel.camera._timestamp.item(), gel.camera._timestamp_last_update.item()
                    )
            verify(task)
        gel._timestamp = gel._timestamp.float()
        with self.assertRaisesRegex(ValueError, "timer reverted"):
            verify(task)

    def test_freshness_unchanged(self):
        import telemetry

        stale = dict(outdated=False, age_ticks=2.0)
        with self.assertRaisesRegex(ValueError, "stale sensor at consumption left_tactile"):
            telemetry.check_consumed(None, {"left_tactile": stale})


class ResetTest(unittest.TestCase):
    setUp = Test.setUp
    execute = Test.execute

    def test_plan_failure_diagnostics(self):
        from reset_trace import ResetPlanningFailure

        class Planner:
            calls = 0

            def plan_path(self, **kw):
                self.calls += 1
                return NS(
                    success=torch.tensor(False),
                    attempts=3,
                    status="simulated_fail",
                    position_error=torch.tensor([0.04]),
                    valid_query=False,
                )

        planner = Planner()
        self.task._robot_manager = NS(planner=planner)
        original = self.task.reset

        def reset(seed, instructions):
            original(seed, instructions)
            result = planner.plan_path(pre_dis=0.008)
            self.task.plan_success = bool(result.success.item())

        self.task.reset = reset
        with self.assertRaises(ResetPlanningFailure):
            self.execute()
        self.assertNotIn("plan_path", vars(planner))
        self.assertEqual(planner.calls, 1)
        self.assertEqual(self.task.take_action_cnt, 0)
        self.assertFalse((self.out / "2").exists())
        self.assertFalse((self.out / "1/commands.jsonl").exists())
        failure = json.loads((self.out / "1/planner_failure.json").read_text())[0]
        self.assertEqual(failure["result"]["attempts"], 3)
        self.assertEqual(failure["goal"]["pre_dis"], 0.008)
        self.assertEqual(json.loads((self.out / "progress.json").read_text())["remaining"], [2])

    def test_success_no_side_effects(self):
        from reset_trace import watch

        result = NS(success=torch.tensor(True))
        fun = lambda **kw: result
        planner = NS(plan_path=fun)
        self.task._robot_manager = NS(planner=planner)
        with watch(self.task, self.out) as failures:
            self.assertIs(planner.plan_path(), result)
        self.assertIs(planner.plan_path, fun)
        self.assertFalse(failures)

    def test_unclassified_reset_must_stop(self):
        orig = self.task.reset

        def reset(seed, instructions):
            orig(seed, instructions)
            self.task.plan_success = False

        self.task.reset = reset
        with self.assertRaisesRegex(ValueError, "unclassified"):
            self.execute()
        self.assertNotIn("reason", json.loads((self.out / "1/result.json").read_text()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
