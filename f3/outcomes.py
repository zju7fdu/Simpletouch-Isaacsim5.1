"""Additional predeclared diagnostics. No model selection, no training feedback."""

import json, zipfile
import numpy as np
from audit import BASE, read
from factor_data import LABELS


def validate_grid(rows):
    expected = {
        (r["key"], r["root"], r["phase"], h, k)
        for r in read(BASE / "factor/dev.json")
        for h in range(5, r["h"] + 1, 5)
        for k in LABELS
    }
    actual = {(r["key"], r["id"], r["phase"], r["span"], r["src"]) for r in rows}
    assert expected == actual and len(rows) == len(expected) == 172
    for r in rows:
        assert all(np.isfinite(r[k]) and r[k] >= 0 for k in LABELS)


def j1(rows, z, paired):
    yaw = {
        (r["id"], r["tag"]): r
        for r in map(json.loads, (BASE / "index/dev_pairs.jsonl").read_text().splitlines())
        if r["teacher"] and r["injection"].get("yaw", 0)
    }
    detail = []
    for i, w in enumerate(rows):
        key = w["id"], w["seg"].split("_")[0]
        if not w["fork"] or key not in yaw:
            continue
        spec = yaw.pop(key)
        assert w["n"] >= 10 and w["role"] == "recovery" and w["t"] == spec["fork"]
        sign = np.sign(spec["injection"]["yaw"])
        with zipfile.ZipFile(BASE / "joint" / (w["id"] + ".zip")) as file:
            rec = json.loads(file.read(w["seg"] + "/steps.json"))
        assert rec[0]["t"] == w["t"]
        prev = rec[0]["action_executed"][0] * 1000
        for h in (5, 10):
            expert = rec[h]["action_executed"][0] * 1000
            row = dict(
                id=w["id"], seg=w["seg"], h=h, expert_opposite=float(-sign * (expert - prev))
            )
            for name, actions in z.items():
                proposed = float(actions[i, h - 1, 0]) * 1000
                row[name + "_opposite"] = float(-sign * (proposed - prev))
                row[name + "_error"] = abs(proposed - expert)
            for ref in z:
                if ref != "early":
                    row["vs_" + ref + "_error"] = row["early_error"] - row[ref + "_error"]
            detail.append(row)
    assert not yaw and len(detail) == 26
    tables = {}
    for h in (5, 10):
        sample = [r for r in detail if r["h"] == h]
        tables[str(h)] = {k: paired(sample, k) for k in sample[0] if k not in ("id", "seg", "h")}
    return tables, detail


def generated(root, names, paired, swaps):
    rows = []
    tables = {}
    edges = {}
    for folder in names:
        name = "early_init" if folder == "S0" else folder
        raw = read(root / folder / "forecasts.json")
        validate_grid(raw)
        tables[name], edge = swaps(raw)
        edges[name] = {(r["key"], r["axis"], r["span"], r["src_R"]): r for r in edge}
        for r in raw:
            assert abs((r["left"] + r["right"]) / 2 - r["real"]) < 1e-10
            assert r["persistence"] >= 0 and np.isfinite(r["persistence"])
            rows.append(dict(model=name, **r))
    key = lambda r: (r["key"], r["span"], r["src"])
    predictions = {(r["model"], *key(r)): r for r in rows}
    loss = {}
    for h in (5, 10):
        sample = [r for r in rows if r["span"] == h and r["model"] == "early"]
        for r in sample:
            r["vs_persistence"] = r["real"] - r["persistence"]
            for ref in sorted(set(tables) - {"early"}):
                b = predictions[(ref,) + key(r)]
                assert np.isclose(r["persistence"], b["persistence"], rtol=1e-5, atol=1e-8)
                r["vs_" + ref] = r["real"] - b["real"]
        loss[str(h)] = {k: paired(sample, k) for k in sample[0] if k.startswith("vs_")}
        for name in tables:
            sample = [r for r in rows if r["span"] == h and r["model"] == name]
            loss[str(h)][name] = {
                f: paired(sample, f) for f in ("real", "left", "right", "persistence")
            }
    deltas = {}
    records = []
    for k, r in edges["early"].items():
        x = dict(r)
        for ref in sorted(set(tables) - {"early"}):
            b = edges[ref][k]
            for field in ("both", "gap"):
                x["vs_" + ref + "_" + field] = r[field] - b[field]
        records.append(x)
    for h in (5, 10):
        for axis in ("arm", "jaw"):
            sample = [r for r in records if r["span"] == h and r["axis"] == axis]
            deltas[axis + "_" + str(h)] = {
                k: paired(sample, k) for k in sample[0] if k.startswith("vs_")
            }
    # Use only the archived sensor's existing area-above-0.01mm measurement.
    # Post-action strata are descriptive, never supplied to a predictor.
    groups = {}
    for fork in read(BASE / "factor/dev.json"):
        with zipfile.ZipFile(BASE / "factor" / (fork["key"] + ".zip")) as z:
            for src in LABELS:
                seq = json.loads(z.read(src + "/steps.json"))
                for h in range(5, fork["h"] + 1, 5):
                    state = seq[h]["contact_state"]
                    status = "".join(
                        "1" if finger["area_above_0p01mm_px"] > 0 else "0" for finger in state
                    )
                    groups[fork["key"], h, src] = str(h) + "_" + status
    by_contact = {}
    for category in sorted(set(groups.values())):
        by_contact[category] = {}
        for name in tables:
            sample = [r for r in rows if r["model"] == name and groups[key(r)] == category]
            by_contact[category][name] = dict(
                n=len(sample),
                **{k: paired(sample, k) for k in ("real", "left", "right", "persistence")},
            )
    return dict(scores=tables, loss=loss, comparisons=deltas, contact=by_contact), records


def checks(stats, forecasts, joint, continuity, has_time):
    # Predeclared directional evidence, not a hypothesis test or an authorization gate.
    arm = forecasts["comparisons"]["arm_10"]
    mse = forecasts["loss"]["10"]
    ok = lambda a, k: a[k]["root_mean"] > 0
    improved = lambda a, k: a[k]["root_mean"] < 0
    decision = {
        "arm10_both_vs_late_and_init": all(
            ok(arm, "vs_" + ref + "_both") for ref in ("late", "early_init")
        ),
        "arm10_gap_vs_late_and_init": all(
            ok(arm, "vs_" + ref + "_gap") for ref in ("late", "early_init")
        ),
        "mse10_vs_late_init_persistence": all(
            improved(mse, "vs_" + ref) for ref in ("late", "early_init", "persistence")
        ),
        "continuous": all(continuity.values()),
        "recovery_arm_vs_S0_and_late": all(
            improved(stats["recovery"]["paired"], "vs_" + ref + "_arm") for ref in ("S0", "late")
        ),
        "J1_error10_vs_S0_and_late": all(
            improved(joint["10"], "vs_" + ref + "_error") for ref in ("S0", "late")
        ),
        "time_only_control": None,
    }
    if has_time:
        decision["time_only_control"] = improved(mse, "vs_time") and improved(
            stats["recovery"]["paired"], "vs_time_arm"
        )
    return decision
