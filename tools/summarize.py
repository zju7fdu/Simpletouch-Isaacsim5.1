"""Report sampled whole-GPU usage and completion without scoring partial runs."""

import csv
import json
import sys
from pathlib import Path


def read(path):
    out = {}
    if (path / "gpu.csv").exists():
        with (path / "gpu.csv").open() as fp:
            rows = [(int(r[1]), int(r[2])) for r in csv.reader(fp) if len(r) == 4]
        if rows:
            out.update(
                samples=len(rows),
                peak_used_MiB=max(x for x, y in rows),
                min_free_MiB=min(y for x, y in rows),
            )
    final = (path / "eval.json").exists()
    file = path / ("eval.json" if final else "progress.json")
    if file.exists():
        payload = json.loads(file.read_text())
        for k in ("planned", "attempted", "completed", "successes", "errors"):
            out[k] = payload[k]
        out["success_rate"] = None
        if (
            final
            and not out["errors"]
            and out["completed"] == out["planned"]
            and out["planned"] > 0
        ):
            out["success_rate"] = out["successes"] / out["planned"]
    return out


if __name__ == "__main__":
    print(json.dumps(read(Path(sys.argv[1])), indent=2))
