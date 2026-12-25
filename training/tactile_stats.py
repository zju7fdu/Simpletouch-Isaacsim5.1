"""Apply the stock encoder's RGB geometry to every 5.1 training frame, combining both fingers."""

import os, json, hashlib, time, sys
from pathlib import Path
import cv2, h5py, numpy as np, torch
from torch.nn.functional import interpolate

root = Path(os.environ["S0"])
out = root / "audit/moments"
out.mkdir(exist_ok=True, parents=True)
cv2.setNumThreads(1)
torch.set_num_threads(4)


def one(i):
    p = root / f"train_data/insert_hole/clean/{i}.hdf5"
    r = json.loads((root / f"audit/streams/{i}.json").read_bytes())
    assert hashlib.sha256(p.read_bytes()).hexdigest() == r["input_sha"]
    n = r["frames"]
    s = np.zeros(3)
    sq = s.copy()
    with h5py.File(p, "r") as f:
        for side in ["left", "right"]:
            rgb = f["tactile/" + side + "_gsmini/rgb"][:]
            for j in range(0, n, 32):
                v = np.stack(
                    [
                        cv2.imdecode(np.frombuffer(bytes(x), np.uint8), cv2.IMREAD_COLOR)
                        for x in rgb[j : j + 32]
                    ]
                )
                x = torch.from_numpy(v).float().permute(0, 3, 1, 2) / 255
                h, w = x.shape[-2:]
                factor = 256 / min(h, w)
                H, W = round(h * factor), round(w * factor)
                x = interpolate(
                    x, size=(H, W), mode="bilinear", align_corners=False, antialias=True
                )
                x = x[
                    :,
                    :,
                    (H - 224) // 2 : (H - 224) // 2 + 224,
                    (W - 224) // 2 : (W - 224) // 2 + 224,
                ].double()
                s += x.sum((0, 2, 3)).numpy()
                sq += x.square().sum((0, 2, 3)).numpy()
    (out / f"{i}.json").write_text(
        json.dumps(dict(raw=r["sha256"], sum=s.tolist(), sq=sq.tolist(), pixels=n * 2 * 224**2))
    )
    print("stats", i, n)


while True:
    for i in range(50):
        if not (out / f"{i}.json").exists() and (root / f"audit/streams/{i}.json").is_file():
            one(i)
    if len(list(out.glob("*.json"))) == 50:
        break
    if "--watch" not in sys.argv:
        sys.exit(2)
    time.sleep(10)
rows = [json.loads((out / f"{i}.json").read_bytes()) for i in range(50)]
pixels = sum(r["pixels"] for r in rows)
mean = np.sum([r["sum"] for r in rows], 0) / pixels
std = np.sqrt(np.sum([r["sq"] for r in rows], 0) / pixels - mean**2)
res = dict(
    name="s0_isaac51_insert_hole_rgb_v1",
    episodes=50,
    frames=pixels // (2 * 224**2),
    mean=mean.tolist(),
    std=std.tolist(),
    sources=[r["raw"] for r in rows],
)
print(res["frames"], mean, std)
(root / "index/tactile.json").write_text(json.dumps(res, indent=2) + "\n")

ref = json.loads((Path(__file__).resolve().parents[1] / "configs/tactile.json").read_bytes())
assert res["sources"] == ref["sources"] and res["frames"] == ref["frames"]
for k in ("mean", "std"):
    np.testing.assert_allclose(res[k], ref[k], atol=1e-7, rtol=0)
