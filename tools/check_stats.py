"""Compare the stat documents without requiring identical file creation times."""

import json
import sys
from pathlib import Path


def load_stats(path):
    data = json.loads(Path(path).read_bytes())
    meta = data["metadata"]
    del meta["generated_at_utc"]
    for entry in meta["episodes"]:
        del entry["mtime_ns"]
    return data


def check_stats(ref, actual):
    if load_stats(ref) != load_stats(actual):
        raise ValueError("Different episode hashes, action statistics or preprocessing settings")
    print("Verified episode bytes, frame counts, action and state statistics")


if __name__ == "__main__":
    check_stats(*sys.argv[1:])
