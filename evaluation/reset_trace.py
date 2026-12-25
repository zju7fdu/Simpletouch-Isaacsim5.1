"""Observe cuRobo return codes only. No additional plans, frames or resets."""

import math
from contextlib import contextmanager
from contract import save, require


class ResetPlanningFailure(RuntimeError):
    pass


def primitive(x):
    if hasattr(x, "tolist"):
        return primitive(x.tolist())
    if isinstance(x, (tuple, list)):
        return [primitive(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if x is None or isinstance(x, (int, float, str, bool)):
        return x
    return str(x)


@contextmanager
def watch(task, folder):
    manager = getattr(task, "_robot_manager", None)
    planner = getattr(manager, "planner", None)
    failures = []
    if planner is None:
        yield failures
        return
    original = planner.plan_path
    local = "plan_path" in vars(planner)
    calls = 0

    def observe(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        if not result.success.item():
            details = {
                k: primitive(getattr(result, k, None))
                for k in ("status", "attempts", "valid_query", "position_error", "rotation_error")
            }
            goal = {
                k: primitive(kwargs.get(k))
                for k in (
                    "target_ee_pose",
                    "pre_dis",
                    "constraint_pose",
                    "time_dilation_factor",
                    "curr_joint_pos",
                    "curr_joint_vel",
                )
            }
            failures.append(
                dict(
                    call=calls,
                    physics_tick=int(task._physics_step_count),
                    goal=goal,
                    result=details,
                )
            )
            save(folder / "planner_failure.json", failures)
        return result

    planner.plan_path = observe
    try:
        yield failures
    finally:
        if local:
            planner.plan_path = original
        else:
            del planner.plan_path


def reset_once(task, seed, folder):
    with watch(task, folder) as failures:
        task.reset(seed=seed, instructions=["Empty"])
    require(int(task.cfg.seed) == seed, "reset seed mismatch")
    require(task.take_action_cnt == 0, "reset advanced policy action counter")
    if failures and not task.plan_success:
        raise ResetPlanningFailure("native arm planner failed before policy query")
    require(task.plan_success and not failures, "unclassified native reset error")
