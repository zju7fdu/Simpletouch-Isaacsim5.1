"""Recompute F1-N input statistics and S0-specific jaw balancing, using train only."""

import hashlib, json, zipfile
import numpy as np
from factor_data import BASE, ROOT, Factor, order, read, sha
from joint_data import HoleDataset
from lineage import lineage

WORK = BASE.parent
CKPT = BASE / "global_step_20000"


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def command_raw(s):
    h = int(s["command_valid"].sum())
    assert h in (5, 10) and np.array_equal(s["command_valid"], np.arange(50) < h)
    x = s["executed"][:h].copy()
    x[:, :7] -= s["observation"]["observation/state"][:7]
    assert np.isfinite(x).all()
    return x


def condition(s, stats, h):
    x = command_raw(s)[:h]
    assert x.shape == (h, 8)
    lo, hi = np.asarray([stats["q01"], stats["q99"]], np.float32)
    return (x - lo) / (hi - lo + 1e-6) * 2 - 1


def queries(ds):
    start = {}
    for i, r in enumerate(ds.rows):
        if r["teacher"] and (r["t"] - start.setdefault((r["id"], r["seg"]), r["t"])) % 25 == 0:
            yield i


def jaw_balance():
    stats = read(CKPT / "norm_stats.json")["norm_stats"]["actions"]
    lo, hi = stats["q01"][7], stats["q99"][7]
    rows = HoleDataset(BASE, "train", "joint").rows
    values = []
    for k in sorted({r["id"] for r in rows}):
        with zipfile.ZipFile(BASE / "joint" / (k + ".zip")) as z:
            subset = [r for r in rows if r["id"] == k and r["teacher"]]
            for seg in sorted({r["seg"] for r in subset}):
                seq = json.loads(z.read(seg + "/steps.json"))
                for r in subset:
                    if r["seg"] != seg:
                        continue
                    t = r["t"] - seq[0]["t"]
                    u = np.array(
                        [a["action_executed"][7] for a in seq[t + 1 : t + 1 + r["n"]]], np.float32
                    )
                    assert len(u) == r["n"]
                    values.append(float((((u - lo) / (hi - lo + 1e-6) * 2 - 1) ** 2).mean()))
    assert len(values) == 2636
    return float(np.mean(values))


def audit():
    assert __debug__
    manifest = read(BASE / "index/jpeg_manifest.json")
    for r in manifest:
        assert r["name"].startswith(("train_", "dev_"))
        assert sha(BASE / "joint" / r["name"]) == r["sha256"]
    assert {f.name for f in (BASE / "joint").iterdir()} == {r["name"] for r in manifest}
    train, dev = Factor("train"), Factor("dev")
    keys = set()
    raw = []
    roots = []
    for ds, n, m in [(train, 86, 47), (dev, 22, 12)]:
        assert len(ds.forks) == n
        roots.append({r["root"].split("_")[1] for r in ds.forks})
        assert len(roots[-1]) == m
        for i, r in enumerate(ds.forks):
            keys.add(r["key"] + ".zip")
            g = ds.four(i)
            if ds is train:
                raw.extend(command_raw(s) for s in g.values())
    assert not roots[0] & roots[1]
    assert len(keys) == 108 and {p.name for p in ROOT.glob("*.zip")} == keys
    assert len(list(queries(dev.original))) == 152
    x = np.concatenate(raw)
    s = read(BASE / "film_train.json")
    assert sha(ROOT / "train.json") == s["train_sha256"]
    assert (
        x.shape == (3220, 8)
        and hashlib.sha256(x.astype("<f4").tobytes()).hexdigest() == s["values_sha256"]
    )
    np.testing.assert_array_equal(
        np.quantile(x.astype(float), [0.01, 0.99], axis=0), [s["q01"], s["q99"]]
    )
    batches = order(train)
    assert len(batches) == 43 and sorted(sum(batches, [])) == list(range(344))
    jaw_mse = jaw_balance()
    assert np.isfinite(jaw_mse) and jaw_mse > 0
    stats = dict(
        lineage={s: lineage(ds, s, manifest) for s, ds in (("train", train), ("dev", dev))},
        jaw_mse=jaw_mse,
        q01=s["q01"],
        q99=s["q99"],
        jaw_weight=min(1.0, 1.0 / jaw_mse),
        order=batches,
        train_roots=47,
        dev_roots=12,
        train_forks=86,
        dev_forks=22,
        queries=152,
        steps=43,
    )
    save(WORK / "audit.json", stats)
    print(
        "PASS 344 train windows, 86 RR teachers, 3220 commands, 22 dev forks, 152 queries. S0 jaw weight",
        stats["jaw_weight"],
    )


if __name__ == "__main__":
    audit()
