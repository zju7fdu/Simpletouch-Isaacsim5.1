"""Project the full 5.1 sources onto the fields read by the Fast recipe, preserving every timestep."""

import hashlib, json, time, sys
from pathlib import Path
import cv2, h5py, numpy as np
from fetch import ROOT, sha, folder, mapping
from fetch import CONFIG

meta = CONFIG / "episodes.json"
metadata = json.loads(meta.read_bytes())
target = ROOT / "train_data/insert_hole/clean"
target.mkdir(parents=True, exist_ok=True)
log = ROOT / "audit/streams"
log.mkdir(exist_ok=True)
cv2.setNumThreads(1)


def run(row):
    i = row["id"]
    s = row["source_id"]
    m = metadata[str(s)]
    assert s not in range(40, 50) and m["result"] == "success"
    p = folder / f"{i}.hdf5"
    assert p.stat().st_size == row["bytes"] and sha(p) == row["sha256"]
    d = target / p.name
    tmp = d.with_suffix(".tmp")
    streams = ["observation/head/rgb", "tactile/left_tactile/rgb", "tactile/right_tactile/rgb"]
    with h5py.File(p, "r") as src, h5py.File(tmp, "w") as dst:
        ticks = src["step"][:]
        n = len(ticks)
        q = src["embodiment/joint"][:]
        assert (
            n == m["frames"]
            and q.shape == (n, 9)
            and np.isfinite(q).all()
            and np.all(np.diff(ticks) == 2)
        )
        shape = {}
        for k in ["step", "embodiment/joint", *streams]:
            v = src[k][:]
            assert len(v) == n
            if k in streams:
                sizes = set()
                for encoded in v:
                    im = cv2.imdecode(np.frombuffer(bytes(encoded), np.uint8), cv2.IMREAD_COLOR)
                    assert im is not None and im.ndim == 3 and im.shape[-1] == 3
                    sizes.add(im.shape)
                assert len(sizes) == 1
                shape[k] = list(sizes.pop())
            dst.create_dataset(k, data=v)
            assert dst[k][:].tobytes() == v.tobytes()
        for side in ["left", "right"]:
            dst["tactile/" + side + "_gsmini"] = dst["tactile/" + side + "_tactile"]
            assert (
                dst["tactile/" + side + "_gsmini/rgb"].id
                == dst["tactile/" + side + "_tactile/rgb"].id
            )
        dst.attrs["source_sha256"] = row["sha256"]
        dst.attrs["source_episode"] = s
        dst.attrs["source_seed"] = m["source_seed"]
    tmp.replace(d)
    item = dict(
        row,
        frames=n,
        tick0=int(ticks[0]),
        tick_end=int(ticks[-1]),
        image_shapes=shape,
        seed=m["source_seed"],
        result=m["result"],
        input_bytes=d.stat().st_size,
        input_sha=sha(d),
        jaw_min=float(q[:, 7].min()),
        jaw_max=float(q[:, 7].max()),
    )
    (log / f"{i}.json").write_text(json.dumps(item, indent=2) + "\n")
    print(i, s, n, flush=True)


if __name__ == "__main__":
    rows = mapping()["files"]
    while True:
        for r in rows:
            i = r["id"]
            if not (log / f"{i}.json").exists() and (folder / f"{i}.hdf5").exists():
                run(r)
        if len(list(log.glob("*.json"))) == 50:
            break
        if "--watch" not in sys.argv:
            sys.exit(2)
        time.sleep(8)
    out = [json.loads((log / f"{r['id']}.json").read_bytes()) for r in rows]
    assert len(set(r["seed"] for r in out)) == len(out)
    assert sum(r["frames"] for r in out) == 9647
    for r, ref in zip(out, rows):
        assert r["sha256"] == ref["sha256"] and r["source_id"] == ref["source_id"]
        assert sha(target / f"{r['id']}.hdf5") == r["input_sha"]
    (ROOT / "index/streams.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS", sum(x["frames"] for x in out), sum(x["input_bytes"] for x in out), flush=True)
