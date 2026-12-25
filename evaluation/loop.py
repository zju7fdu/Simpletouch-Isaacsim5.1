"""Same plugin, command loop and trace format for offline and live execution."""

import json
import time
import traceback

import numpy as np
import telemetry
from reset_trace import reset_once, ResetPlanningFailure

from contract import PROMPT, require, save, summary


def query(client, packet, folder, step, fm_seed, episode, session):
    required = {
        "observation/state": (8,),
        "observation/head_rgb": (270, 480, 3),
        "observation/left_tactile_rgb": (240, 320, 3),
        "observation/right_tactile_rgb": (240, 320, 3),
    }
    require(
        set(packet) == set(required) | {"prompt"} and packet["prompt"] == PROMPT, "bad prompt/keys"
    )
    for field, shape in required.items():
        x = packet[field]
        require(
            x.shape == shape
            and x.dtype == (np.float32 if shape == (8,) else np.uint8)
            and np.isfinite(x).all(),
            f"invalid {field}",
        )
    key = (fm_seed << 32) + episode * 12 + step // 25
    np.savez(folder / f"input_{step:03d}.npz", **packet, fm_key=key)
    response = client(dict(packet, _session=session, _fm=key))
    require(response["fm_key"] == key, "FM sequence mismatch")
    for name, shape in [("noise", (1, 50, 32)), ("actions", (50, 8))]:
        x = response[name]
        require(x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all(), name)
    np.savez(
        folder / f"output_{step:03d}.npz", noise=response["noise"], actions=response["actions"]
    )
    # msgpack reconstructs NumPy views on immutable bytes. The plugin hands
    # each row to torch.as_tensor, so give it a writable, bit-identical array.
    response["actions"] = response["actions"].copy()
    return response


def rollout(task, policy, folder, fm_seed, episode, session, *, fixture=False):
    policy.reset()
    require(policy._chunk is None and policy._chunk_index == 0, "stale action cache")
    require(task.take_action_cnt == 0 and not task.eval_success, "reset incomplete")
    require(task.cfg.step_lim == 300 and task.cfg.decimation == 2, "command budget or clock drift")
    task.mean_steps = task.cfg.step_lim
    previous = None
    queries = []
    original = policy.client.infer

    def record(packet):
        require(step % 25 == 0 and len(queries) == step // 25, "unexpected requery")
        queries.append(step)
        return query(original, packet, folder, step, fm_seed, episode, session)

    policy.client.infer = record
    outcome = "fixture_end" if fixture else "timeout"
    try:
        with (folder / "commands.jsonl").open("x", buffering=1) as trace:
            for step in range(51 if fixture else 300):
                require(getattr(task, "command_force_override", None) is None, "force override")
                tick = int(task._physics_step_count)
                obs = task._get_observations()
                q = policy._qpos(obs).copy()
                require(int(task._physics_step_count) == tick, "observation advanced physics")
                if not fixture:
                    before = telemetry.frames(task)
                    try:
                        telemetry.check_consumed(previous, before)
                    except ValueError:
                        save(
                            folder / "clock_error.json",
                            dict(
                                phase="consumed",
                                step=step,
                                tick=tick,
                                previous=previous,
                                current=before,
                            ),
                        )
                        raise
                    previous = before
                    uipc = int(task.uipc_sim.world.frame())
                    require(task._last_render_physics_step == tick, "stale observation")
                if step:
                    require(policy._chunk_index == (step - 1) % 25 + 1, "unexpected chunk index")
                policy.eval(task, obs)
                after = int(task._physics_step_count)
                require(
                    task.take_action_cnt == step + 1 and after == tick + 2, "control clock drift"
                )
                require(
                    len(queries) == step // 25 + 1 and policy._chunk_index == step % 25 + 1,
                    "cache drift",
                )
                success = bool(task.eval_success)
                early = not success and bool(task.check_early_stop())
                row = dict(
                    step=step,
                    tick_start=tick,
                    tick_end=after,
                    q=q.tolist(),
                    block_start=queries[-1],
                    index=step % 25,
                    success=success,
                    early=early,
                    target=policy._chunk[step % 25].tolist(),
                    time_ns=time.time_ns(),
                )
                if not fixture:
                    try:
                        row.update(telemetry.capture(task, before, uipc, policy._chunk[step % 25]))
                    except Exception:
                        save(
                            folder / "clock_error.json",
                            dict(
                                phase="post_step",
                                command=row,
                                before=before,
                                after=telemetry.frames(task),
                                uipc_before=uipc,
                                uipc_after=int(task.uipc_sim.world.frame()),
                            ),
                        )
                        raise
                trace.write(json.dumps(row, allow_nan=False) + "\n")
                if success or early:
                    outcome = "success" if success else "early_stop"
                    break
    finally:
        policy.client.infer = original
    return dict(outcome=outcome, commands=int(task.take_action_cnt), queries=queries)


def run_plan(task, policy, out, plan, session, *, prior_results=(), check_reset=None):
    results = list(prior_results)
    ids = plan["seeds"]

    save(out / "progress.json", summary(ids, results))
    offset = len(results)
    require([r["seed"] for r in results] == ids[:offset], "wrong progress prefix")
    for i, seed in enumerate(ids[offset:], start=offset):
        folder = out / str(seed)
        folder.mkdir()
        save(folder / "started.json", dict(seed=seed, index=i, start_ns=time.time_ns()))
        try:
            task.mode = "eval"
            reset_once(task, seed, folder)
            if check_reset is not None:
                check_reset(task)
            row = rollout(task, policy, folder, plan["fm_seed"], i, session)
            task.clean_cache(result="success" if row["outcome"] == "success" else "failed")
        except BaseException as exc:
            error = dict(seed=seed, outcome="error", traceback=traceback.format_exc())
            if isinstance(exc, ResetPlanningFailure):
                error["reason"] = "native_arm_plan_before_query"
            results.append(error)
            save(folder / "result.json", results[-1])
            save(out / "progress.json", summary(ids, results))
            raise
        results.append(dict(seed=seed, **row))
        save(folder / "result.json", results[-1])
        save(out / "progress.json", summary(ids, results))
    return summary(ids, results)
