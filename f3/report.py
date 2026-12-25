"""Endpoint-only comparison on the fixed development split."""

from audit import BASE, WORK, read, save
from joint_data import HoleDataset
import csv
import numpy as np

KEYS = ("S0", "late", "early")
FIELDS = ("jump", "first", "arm", "jaw")
GUARDS = ("jump", "jump_p95", "first")


def save_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(rows, field):
    ids = sorted({r["id"] for r in rows})
    arr = np.array([np.mean([r[field] for r in rows if r["id"] == i]) for i in ids])
    boot = np.random.default_rng(20122026).choice(arr, (20000, len(arr))).mean(1)
    return dict(
        roots=len(ids),
        root_mean=float(arr.mean()),
        negative=int(sum(arr < 0)),
        positive=int(sum(arr > 0)),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def actions(paths):
    data = HoleDataset(BASE, "dev", "joint")
    z = {
        k: np.load(d / (lab + "_actions.npy"), allow_pickle=False) for k, (d, lab) in paths.items()
    }
    meta = {k: read(d / (lab + "_dev.json")) for k, (d, lab) in paths.items()}
    assert all(x.shape == (152, 50, 8) and np.isfinite(x).all() for x in z.values())
    start = {}
    sel = [
        i
        for i, w in enumerate(data.rows)
        if w["teacher"] and (w["t"] - start.setdefault((w["id"], w["seg"]), w["t"])) % 25 == 0
    ]
    assert len(sel) == 152 and all([r["row"] for r in v] == sel for v in meta.values())
    rows = []
    for i, k in enumerate(sel):
        w = data.rows[k]
        s = data[k]
        n = min(25, w["n"])
        y = s["executed"][:n].astype(float) * 1000
        q0 = s["observation"]["observation/state"].astype(float) * 1000
        row = {key: w[key] for key in ("id", "seg", "role", "fork", "t")}
        row.update(n=n, row=k)
        for name, pred in z.items():
            a = pred[i, :n].astype(float) * 1000
            e = a - y
            rec = meta[name][i]
            assert all(rec[f] == row[f] for f in ("id", "row", "seg", "role", "fork", "n"))
            vals = [
                np.linalg.norm(a[0, :7] - q0[:7]),
                np.linalg.norm(e[0, :7]),
                np.abs(e[:, :7]).mean(),
                np.abs(e[:, 7]).mean(),
            ]
            for f, val in zip(FIELDS, vals):
                assert abs(val - rec[f]) < 1e-8
                row[name + "_" + f] = float(val)
            for j in range(7):
                row[f"{name}_first_J{j+1}"] = float(e[0, j])
            if n == 25:
                row[name + "_first3"] = float(abs(e[:3, :7]).mean())
                row[name + "_rest"] = float(abs(e[3:, :7]).mean())
            else:
                row[name + "_first3"] = row[name + "_rest"] = None
        for ref in ("S0", "late"):
            for f in FIELDS:
                row["vs_" + ref + "_" + f] = row["early_" + f] - row[ref + "_" + f]
        rows.append(row)
    groups = dict(
        all=rows,
        recovery=[r for r in rows if r["role"] == "recovery"],
        late_fork=[r for r in rows if r["fork"] and r["seg"].startswith("p2")],
        full25=[r for r in rows if r["n"] == 25],
        short=[r for r in rows if r["n"] < 25],
    )
    stats = {}
    for g, rs in groups.items():
        tab = stats[g] = dict(n=len(rs), roots=len({r["id"] for r in rs}))
        for name in KEYS:
            tab[name] = {f: float(np.mean([r[name + "_" + f] for r in rs])) for f in FIELDS}
            tab[name]["jump_p95"] = float(np.quantile([r[name + "_jump"] for r in rs], 0.95))
            tab[name]["first_joint_mae"] = np.mean(
                [[abs(r[f"{name}_first_J{j+1}"]) for j in range(7)] for r in rs], axis=0
            ).tolist()
            if g == "full25":
                for f in ("first3", "rest"):
                    tab[name][f] = float(np.mean([r[name + "_" + f] for r in rs]))
        tab["continuity"] = {f: tab["early"][f] <= tab["S0"][f] for f in GUARDS}
        tab["paired"] = {k: paired(rs, k) for k in rs[0] if k.startswith("vs_")}
    return stats, rows, z


def swaps(rows):
    cells = {(r["key"], r["span"], r["src"]): r for r in rows}
    assert len(rows) == len(cells) == 172
    table, details = {}, []
    for h, n in [(5, 44), (10, 42)]:
        for i, axis in enumerate(("arm", "jaw")):
            edges = []
            for (key, span, src), r in cells.items():
                if span != h or src[i] != "R":
                    continue
                other = src[:i] + "F" + src[i + 1 :]
                s = cells[key, h, other]
                assert s["id"] == r["id"] and s["phase"] == r["phase"]
                a, b = r[axis + "_gap"], s[axis + "_gap"]
                for x, y, gap in [(r, s, a), (s, r, b)]:
                    assert x["real"] == x[x["src"]] and x[axis + "_swap"] == x[y["src"]]
                    assert np.isfinite(gap) and gap == x[axis + "_swap"] - x["real"]
                edges.append(
                    dict(
                        id=r["id"],
                        key=key,
                        span=h,
                        axis=axis,
                        src_R=src,
                        src_F=other,
                        real=(r["real"] + s["real"]) / 2,
                        gap_R=a,
                        gap_F=b,
                        gap=(a + b) / 2,
                        both=int(a > 0 and b > 0),
                        prefer_R=int(a > 0 and b < 0),
                        prefer_F=int(a < 0 and b > 0),
                        reverse=int(a < 0 and b < 0),
                        tie=int(a == 0 or b == 0),
                    )
                )
            assert len(edges) == n
            sub = dict(n=n, roots=len({e["id"] for e in edges}), gap_by_root=paired(edges, "gap"))
            for f in ("both", "prefer_R", "prefer_F", "reverse", "tie"):
                sub[f] = sum(e[f] for e in edges)
            for f in ("gap", "gap_R", "gap_F", "real"):
                sub[f] = float(np.mean([e[f] for e in edges]))
            table[f"{axis}_{h}"] = sub
            details += edges
    return table, details


def compare_swap(before, after):
    key = lambda r: (r["key"], r["span"], r["axis"], r["src_R"])
    prior = {key(r): r for r in before}
    assert len(prior) == len(after) == 172
    for r in after:
        v = prior[key(r)]
        for f in ("gap", "both", "prefer_R", "prefer_F", "reverse", "tie"):
            r["late_" + f] = v[f]
            r["delta_" + f] = r[f] - v[f]
    return {
        f"{a}_{s}": {
            k: paired([v for v in after if v["span"] == s and v["axis"] == a], k)
            for k in ("delta_gap", "delta_both")
        }
        for a in ("arm", "jaw")
        for s in (5, 10)
    }


def build(root):
    stats, rows, _ = actions({k: (root / k, "final") for k in KEYS})
    assert [v["n"] for v in stats.values()] == [152, 60, 12, 118, 34]
    assert stats["all"]["roots"] == 12
    prior, old = swaps(read(root / "late/swaps.json"))
    after, new = swaps(read(root / "early/swaps.json"))
    paired_edges = compare_swap(old, new)
    save_table(root / "windows.csv", rows)
    save_table(root / "edges.csv", new)
    guards = stats["all"]["continuity"]
    result = dict(
        actions=stats,
        late=prior,
        early=after,
        paired=paired_edges,
        continuity_vs_S0=guards,
        closed_loop=False,
        blind=False,
    )
    save(root / "comparison.json", result)
    lines = [
        "# F3 · S0 配对先导",
        "",
        "每组仅评第 43 步，固定 12 个开发初态。七臂与首跳单位为 mrad，单指为 mm。",
        "",
        "|模型|首跳均值|首跳 P95|首条误差|七臂 MAE|恢复 MAE|晚期 MAE|单指 MAE|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in KEYS:
        a = stats["all"][k]
        vals = [a[f] for f in GUARDS] + [
            a["arm"],
            stats["recovery"][k]["arm"],
            stats["late_fork"][k]["arm"],
            a["jaw"],
        ]
        lines.append("|" + k + "|" + "|".join(f"{v:.6f}" for v in vals) + "|")
    lines += [
        "",
        "三项连续性均未劣于 S0" if all(guards.values()) else "未同时保留 S0 三项连续性，停止扩训。",
        "",
        "|交换|晚期双向正确|早期双向正确|平均交换损失差（晚→早）|按初态等权双向正确率差，百分点 [95% 区间]|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in prior.items():
        u = after[k]
        pair = paired_edges[k]["delta_both"]
        lo, hi = np.array(pair["ci95"]) * 100
        lines.append(
            f"|{k}|{v['both']}/{v['n']}|{u['both']}/{u['n']}|{v['gap']:.3g} → {u['gap']:.3g}|{pair['root_mean']*100:+.2f} [{lo:.2f}, {hi:.2f}]|"
        )
    lines += [
        "",
        "主检验为固定夹爪交换七臂，反向对照固定七臂交换夹爪。交换损失减真实损失在两个方向均为正才算双向正确。区间为按初态分组的描述性 bootstrap。",
        "",
        "S0 无动作条件头，不参与交换计分。单种子离线开发结果，不能证明闭环恢复改善。未启动扩训、盲测或仿真。",
    ]
    text = "\n".join(lines) + "\n"
    (root / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    build(WORK / "results")
