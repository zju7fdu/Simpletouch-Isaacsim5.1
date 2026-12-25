"""Reader for the raw or UniVTAC-compatible JPEG training shards.
Images returned here are RGB uint8. The model input is ONLY the observation dictionary.
All arrays accompanying it are supervision or audit metadata, never online policy inputs.
"""

import json, os, io, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

D = Path(__file__).resolve().parents[1]
VIEWS = ("head", "left_tactile", "right_tactile")
HORIZONS = np.arange(5, 51, 5)


def js(z, path):
    return json.loads(z.read(path + ".json"))


def frame(z, k, t, view):
    base = f"{k}/{t:03d}/{view}"
    if base + ".png" in z.NameToInfo:
        with Image.open(io.BytesIO(z.read(base + ".png"))) as img:
            return np.array(img, dtype=np.uint8)
    import cv2

    # UniVTAC's own OpenCV writer and reader operate on RGB in memory.
    out = cv2.imdecode(np.frombuffer(z.read(base + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
    if out is None:
        raise ValueError(base)
    return out


def policy_input(z, k, r, prompt):
    return {
        "prompt": prompt,
        "observation/state": np.array(r["state"][:8], np.float32),
        **{"observation/" + v + "_rgb": frame(z, k, r["t"], v) for v in VIEWS},
    }


def sample(z, window, rows=None, context=None):
    k = window["seg"]
    t = window["t"]
    n = window["n"]
    if rows is None:
        rows = js(z, k + "/steps")
    if context is None:
        context = js(z, "info")
    i = t - rows[0]["t"]
    assert i >= 0 and rows[i]["t"] == t and n == min(50, len(rows) - 1 - i)
    o = policy_input(z, k, rows[i], context["prompt"])
    cmd = np.zeros((50, 8), np.float32)
    cmd[:n] = np.asarray([r["action_executed"][:8] for r in rows[i + 1 : i + n + 1]], np.float32)
    action_valid = np.arange(50) < n
    teacher_mask = action_valid & bool(window["teacher"])
    # The h-th target is an observation AFTER precisely h executed commands.
    # Absent observations stay masked. No PNG from another path or terminal repeat.
    valid = HORIZONS <= n
    future = np.zeros((10, 2, 240, 320, 3), np.uint8)
    for j, h in enumerate(HORIZONS[valid]):
        assert rows[i + h]["action_index"] == t + h - 1
        for side, v in enumerate(VIEWS[1:]):
            future[j, side] = frame(z, k, t + h, v)
    out = dict(
        observation=o,
        executed=cmd,
        command_valid=action_valid,
        imitation_mask=teacher_mask,
        future_rgb=future,
        future_valid=valid,
        prefix_mask=(np.arange(50)[None, :] < HORIZONS[:, None]) & valid[:, None],
    )
    return out


class HoleDataset:
    def __init__(self, root=D, split="train", media="payload"):
        if split not in ("train", "dev"):
            raise ValueError("Only train and dev have released targets.")
        self.root = Path(root)
        self.media = media
        self.split = split
        self.rows = [
            json.loads(l)
            for l in (self.root / "index" / (split + ".jsonl")).read_text().splitlines()
        ]
        assert all(x["id"].startswith(split + "_") for x in self.rows)
        self._clear()

    def _clear(self):
        self._pid = os.getpid()
        self._zip = None
        self._id = None
        self._steps = {}

    def __getstate__(self):
        return dict(self.__dict__, _zip=None, _steps={}, _id=None, _pid=None)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if os.getpid() != self._pid:
            self._clear()
        w = self.rows[index]
        if self._id != w["id"]:
            if self._zip is not None:
                self._zip.close()
            self._zip = zipfile.ZipFile(self.root / self.media / (w["id"] + ".zip"))
            self._id = w["id"]
            self._steps = {}
            self._m = js(self._zip, "info")
            assert self._m["split"] == self.split
        if w["seg"] not in self._steps:
            self._steps[w["seg"]] = js(self._zip, w["seg"] + "/steps")
        return sample(self._zip, w, self._steps[w["seg"]], self._m)
