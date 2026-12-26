"""Enforce complete, comparable endpoint receipts before reuse or analysis."""

import hashlib
from audit import WORK, BASE, read


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def outputs(mode):
    names = ["final_actions.npy", "final_dev.json"]
    if mode != "action_only":
        names.append("forecasts.json")
    if mode != "S0":
        names += ["experts.pt", "fit.json", "changes.json"]
        if mode != "action_only":
            names.append("swaps.json")
    return names


def verify(folder, expected=None):
    mode = folder.name
    rec = read(folder / "complete.json")
    sig = rec["signature"]
    assert sig["method"] == mode and sig["steps"] == (0 if mode == "S0" else 43)
    assert sig["aux"] == (0.0 if mode == "action_only" else 0.01)
    assert sig["data"] == digest(WORK / "manifest.sha256") and sig["audit"] == digest(
        WORK / "audit.json"
    )
    assert sig["base"] == (BASE / "s0.sha256").read_text().split()[0]
    if expected is not None:
        assert sig == expected
    assert set(rec["files"]) == set(outputs(mode))
    for name in outputs(mode):
        assert digest(folder / name) == rec["files"][name], (mode, name)
    if mode != "S0":
        fit = read(folder / "fit.json")
        assert fit["signature"] == sig and [x["step"] for x in fit["history"]] == list(range(1, 44))
    return {k: v for k, v in sig.items() if k not in ("method", "steps", "aux")}
