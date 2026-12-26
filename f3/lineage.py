"""Reconstruct the two action factors from recorded trajectories, independent of filenames."""

import hashlib, json, zipfile
import numpy as np
from factor_data import BASE, ROOT, LABELS
from joint_data import js, VIEWS


def lineage(ds, split, manifest):
    pairs = {
        (p["id"], p["tag"]): p
        for p in map(json.loads, (BASE / "index" / f"{split}_pairs.jsonl").read_text().splitlines())
    }
    sources = {m["name"]: m["source"] for m in manifest}
    counts = dict(
        commands=0, windows=0, restore_max=0.0, head_clock_rebased=0, counter_offset_commands=0
    )
    for r in ds.forks:
        root, phase, t, h = r["root"], r["phase"], r["t"], r["h"]
        with (
            zipfile.ZipFile(ROOT / (r["key"] + ".zip")) as z,
            zipfile.ZipFile(BASE / "joint" / (root + ".zip")) as parent,
        ):
            m = js(z, "info")
            spec = m["spec"]
            assert all(spec[k] == r[k] for k in ("root", "key", "phase", "t"))
            assert spec["source"] == sources[root + ".zip"]
            assert spec["hash"] == pairs[root, phase]["fork_hash"]
            fork = js(parent, phase + "_inject/steps")[-1]
            assert fork["t"] == t and fork["image_sha"] == m["packet"]
            commands = {
                k: np.array(
                    [
                        a["action_executed"]
                        for a in js(parent, phase + "_" + v + "/steps")[1 : h + 1]
                    ],
                    "<f4",
                )
                for k, v in [("R", "recovery"), ("F", "fast")]
            }
            for k in LABELS:
                rows = js(z, k + "/steps")
                first = rows[0]
                assert first["t"] == t and first["image_sha"] == m["packet"]
                for field in ("state", "vel", "object", "hand", "relative", "target_world"):
                    assert first[field] == fork[field], (r["key"], k, field)
                meta = m["segments"][k]
                measured = max(first["restore_error"].values())
                assert measured == meta["restore_error"] and np.isfinite(measured)
                counts["restore_max"] = max(counts["restore_max"], measured)
                executed = np.array([a["action_executed"] for a in rows[1:]], "<f4")
                assert hashlib.sha256(executed.tobytes()).hexdigest() == meta["command_hash"]
                expected = np.column_stack([commands[k[0]][:, :7], commands[k[1]][:, 7:]])
                assert expected.shape == (h, 9) and np.array_equal(executed[:h], expected), (
                    r["key"],
                    k,
                )
                assert np.array_equal(expected[:, 7], expected[:, 8])
                clocks = first["restored_clock"]
                counts["head_clock_rebased"] += int(first["clock"]["head"] != clocks["head"])
                for j, a in enumerate(rows[1 : h + 1], 1):
                    assert a["t"] == t + j == a["action_index"] + 1
                    assert (
                        a["action_count"] == first["action_count"] + j == fork["action_count"] + j
                    )
                    assert a["action_count"] - a["t"] in (0, 1)
                    counts["counter_offset_commands"] += a["action_count"] - a["t"]
                    assert np.array_equal(a["action_commanded"], executed[j - 1, :8])
                    for field in ("physics_step", "render", "uipc"):
                        assert a[field] - first[field] == 2 * j, (r["key"], k, j, field)
                    for view in VIEWS:
                        now = a["clock"][view]
                        assert (
                            now["_frame"] == clocks[view]["_frame"] + 1
                            and now["_timestamp_last_update"]
                            > clocks[view]["_timestamp_last_update"]
                        ), (r["key"], k, j, view)
                    clocks = a["clock"]
                counts["commands"] += h
                counts["windows"] += 1
    return counts
