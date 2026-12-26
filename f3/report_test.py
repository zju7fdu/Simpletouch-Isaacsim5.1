"""Offline end-to-end regression with synthetic scores. Writes only to a temporary directory."""

import contextlib, io, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from audit import WORK, BASE, read, save
from receipts import digest, outputs, verify
from factor_data import LABELS
from schedule import WORLD
from forecast import score_row
from evaluate import evaluate
from report import build, swaps


class Dummy:
    _device = "cpu"

    def infer_batch(self, batch, noise):
        assert set(batch[0]) == {
            "observation/head_rgb",
            "observation/left_tactile_rgb",
            "observation/right_tactile_rgb",
            "prompt",
            "observation/state",
        }
        return np.repeat(batch[0]["observation/state"][None, None], 50, axis=1)


def predictions(p, head, ds, i, stats):
    r = ds.forks[i]
    for h in range(5, r["h"] + 1, 5):
        for src in LABELS:
            # time ties and early is perfect. late predicts R in both directions.
            loss = {
                k: float(
                    1 + (k != src if stats == "early" else k[0] == "F" if stats == "late" else 0)
                )
                for k in LABELS
            }
            row = score_row(r, h, src, loss)
            yield {
                **row,
                "endpoint": row,
                "left": row["real"],
                "right": row["real"],
                "persistence": 2.0,
            }


def fixture(root, name):
    d = root / name
    d.mkdir()
    trained = name != "S0"
    with patch("evaluate.forecast", predictions), patch("evaluate.exchange", predictions):
        for rank in reversed(range(WORLD)):
            evaluate(
                Dummy(),
                SimpleNamespace(mode=name) if trained else None,
                name,
                d,
                rank,
                WORLD,
                lambda: None,
            )
    sig = dict(
        method=name,
        aux=0.0 if name == "action_only" else 0.01,
        steps=43 if trained else 0,
        data=digest(WORK / "manifest.sha256"),
        audit=digest(WORK / "audit.json"),
        base=(BASE / "s0.sha256").read_text().split()[0],
        synthetic=True,
        world=WORLD,
        global_batch=8,
    )
    if trained:
        (d / "experts.pt").write_bytes(b"test fixture")
        save(d / "changes.json", {})
        save(d / "fit.json", dict(signature=sig, history=[dict(step=i + 1) for i in range(43)]))
    save(d / "complete.json", dict(signature=sig, files={k: digest(d / k) for k in outputs(name)}))


def must_fail(fn):
    try:
        fn()
    except (FileNotFoundError, AssertionError):
        return
    raise AssertionError("corrupt result accepted")


def test(root):
    must_fail(lambda: build(root))
    for name in ("S0", "late", "early", "time", "action_only"):
        fixture(root, name)
        if name in ("early", "time", "action_only"):
            with contextlib.redirect_stdout(io.StringIO()):
                build(root)
            report = read(root / "comparison.json")
            assert report["forecast"]["scores"]["early"]["arm_10"]["both"] == 42
            assert (
                report["early"]["jaw_5"]["both"] == 44
                and report["late"]["arm_10"]["prefer_R"] == 42
            )
            assert report["J1_yaw"]["10"]["early_error"]["roots"] == 11
            assert report["directional_checks"]["continuous"]
            assert report["directional_checks"]["time_only_control"] is (
                None if name == "early" else False
            )
    path = root / "early" / "swaps.json"
    rows = read(path)
    rows[-1] = rows[0]
    must_fail(lambda: swaps(rows))
    save(path, rows)
    must_fail(lambda: verify(root / "early"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp))
    print(
        f"PASS simulated {WORLD}-rank collection, both reports, ties, one-sided bias, missing/duplicate/corrupt rows"
    )
