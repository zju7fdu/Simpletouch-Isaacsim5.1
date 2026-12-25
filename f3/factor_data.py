"""Keep all four observed outcomes for each initial state, on one common valid horizon."""

from pathlib import Path
import zipfile, json, hashlib
import numpy as np
import os

BASE = Path(os.environ["F3_ROOT"]) / "inputs"
ROOT = BASE / "factor"
import joint_data as jd

LABELS = ("RR", "RF", "FR", "FF")


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Factor:
    def __init__(self, split):
        assert split in ("train", "dev")
        self.forks = read(ROOT / (split + ".json"))
        self.rows = []
        approved = {
            (p["id"], p["tag"]): p
            for p in (
                json.loads(l)
                for l in (BASE / "index" / (split + "_pairs.jsonl")).read_text().splitlines()
            )
        }
        self.original = jd.HoleDataset(BASE, split, "joint")
        self.ref = []
        for r in self.forks:
            assert r["root"].startswith(split + "_") and r["h"] in (5, 10)
            a = approved[r["root"], r["phase"]]
            assert r["t"] == a["fork"] and a["teacher"] and a["recovery_index"] >= 0
            self.ref.append(a["recovery_index"])
            for k in LABELS:
                self.rows.append(dict(id=r["root"], seg=k, n=r["h"], teacher=k == "RR", t=r["t"]))
        self.cache = None

    def __len__(self):
        return len(self.rows)

    def four(self, i):
        if self.cache is not None and self.cache[0] == i:
            return self.cache[1]
        r = self.forks[i]
        k = r["key"]
        h = r["h"]
        path = ROOT / (k + ".zip")
        assert sha(path) == r["sha"]
        group = {}
        with zipfile.ZipFile(path) as z:
            m = jd.js(z, "info")
            assert m["spec"]["key"] == k and m["spec"]["t"] == r["t"]
            for arm in LABELS:
                rows = jd.js(z, arm + "/steps")
                assert len(rows) > h and m["segments"][arm]["clock"]
                x = jd.sample(
                    z, dict(seg=arm, n=h, t=r["t"], teacher=arm == "RR"), rows[: 1 + h], m
                )
                assert int(x["imitation_mask"].sum()) == int(arm == "RR") * h
                group[arm] = x
            ref = self.original[self.ref[i]]
            assert ref["imitation_mask"][:h].all()
            assert np.array_equal(ref["executed"][:h], group["RR"]["executed"][:h])
            for x in group.values():
                assert all(
                    np.array_equal(x["observation"][a], ref["observation"][a])
                    for a in x["observation"]
                )
            for x, y in [("RR", "FR"), ("RF", "FF"), ("RR", "RF"), ("FR", "FF")]:
                a, b = (group[c]["executed"][:h] for c in (x, y))
                assert np.array_equal(a[:, :7], b[:, :7]) == (x[0] == y[0])
                assert np.array_equal(a[:, 7], b[:, 7]) == (x[1] == y[1])
        self.cache = (i, group)
        return group

    def __getitem__(self, j):
        return self.four(j // 4)[LABELS[j % 4]]


def order(ds):
    ids = np.random.default_rng(19122026).permutation(len(ds.forks))
    return [
        [int(i) * 4 + k for i in ids[start : start + 2] for k in range(4)]
        for start in range(0, len(ids), 2)
    ]
