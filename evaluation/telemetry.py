"""Read existing buffers only. No extra render, observation or stepping."""

import numpy as np
from contract import require


def frames(t):
    cams = dict(t._camera_manager.cameras)
    cams.update({k: v.sensor.camera for k, v in t._tactile_manager.tactiles.items()})
    result = {}
    for k, c in cams.items():
        n, ts, last = [
            getattr(c, x).flatten()[0].item()
            for x in ("_frame", "_timestamp", "_timestamp_last_update")
        ]
        outdated = getattr(c, "_is_outdated", None)
        pending = bool(outdated.flatten()[0].item()) if outdated is not None else False
        result[k] = dict(
            outdated=pending, frame=int(n), ts=ts, last=last, age_ticks=(ts - last) / t.physics_dt
        )
    return result


def capture(t, before, uipc, action):
    r = t._robot_manager.robot
    target = r._joint_pos_target_sim.flatten().tolist()
    internal = r._data.joint_pos_target.flatten().tolist()
    expected = np.r_[action, action[-1]]
    require(target == internal and np.array_equal(target, expected), "9D linked target drift")
    require(t._physics_step_count == t._last_render_physics_step, "stale render")
    require(t.uipc_sim.world.frame() == uipc + 2, "UIPC tick drift")
    after = frames(t)
    check_post_step(before, after, set(t._camera_manager.cameras))
    rel = t.metadata["rel_pose"]
    pose = t.prism.get_pose()
    hand = pose.rebase(t._robot_manager.get_gripper_center_pose())
    axis = pose.rebase(t.target_pose).to_transformation_matrix()[2, 2]
    return dict(
        q_after=r.data.joint_pos.flatten().tolist(),
        target9=target,
        render=int(t._last_render_physics_step),
        uipc=int(uipc + 2),
        sensors_before=before,
        sensors_post_step=after,
        pending_read=[k for k, v in after.items() if v["outdated"]],
        rel_pose=rel,
        depth_mm=-float(rel[2]) * 1000,
        axis_dot=float(axis),
        slip_mm=float(hand[2] - t.origin_inhand_pose[2]) * 1000,
    )


def check_consumed(previous, current):
    # This call follows the native read, before sending the next command.
    require(previous is None or previous.keys() == current.keys(), "camera set changed")
    for k, now in current.items():
        require(
            not now["outdated"] and abs(now["age_ticks"]) <= 0.1,
            f"stale sensor at consumption {k}: {now}",
        )
        if previous is not None:
            check_delta(k, previous[k], now)


def check_delta(k, old, now):
    require(
        now["frame"] == old["frame"] + 1
        and abs((now["last"] - old["last"]) * 120 - 2) <= 0.1
        and abs((now["ts"] - old["ts"]) * 120 - 2) <= 0.1
        and abs(now["age_ticks"]) <= 0.1,
        f"sensor clock drift {k} {old} -> {now}",
    )


def check_post_step(before, after, rgb):
    require(before.keys() == after.keys(), "camera set changed")
    for k, now in after.items():
        old = before[k]
        if now["outdated"]:
            # A lazy RGB buffer may be pending until the next native read.
            # On termination no one consumes it. Never force an extra read.
            require(
                k in rgb
                and now["frame"] == old["frame"]
                and now["last"] == old["last"]
                and abs((now["ts"] - old["ts"]) * 120 - 2) <= 0.1
                and abs(now["age_ticks"] - 2) <= 0.1,
                f"invalid pending sensor clock {k} {old} -> {now}",
            )
        else:
            check_delta(k, old, now)
