"""Download only the 50 pinned training trajectories, renumbered by training slot."""

import os
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(os.environ["S0"])
CONFIG = Path(__file__).resolve().parents[1] / "configs"
folder = ROOT / "inputs/insert_hole/clean"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda: f.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def mapping():
    data = json.loads((CONFIG / "train.json").read_text())
    if [(x["id"], x["source_id"]) for x in data["files"]] != list(
        enumerate([*range(40), *range(50, 60)])
    ):
        raise ValueError("Unexpected source split")
    return data


def main():
    from huggingface_hub import hf_hub_download

    data = mapping()
    folder.mkdir(parents=True, exist_ok=True)
    for row in data["files"]:
        dst = folder / f"{row['id']}.hdf5"
        if dst.exists():
            if sha(dst) != row["sha256"]:
                raise ValueError(f"Existing file differs: {dst}")
            continue
        src = Path(
            hf_hub_download(
                repo_id=data["repo"],
                repo_type="dataset",
                filename=row["source"],
                revision=data["revision"],
            )
        )
        if src.stat().st_size != row["bytes"] or sha(src) != row["sha256"]:
            raise ValueError(f"Invalid HDF5: {row['source']}")
        tmp = dst.with_suffix(".part")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        print(row["source"], "->", dst, flush=True)


if __name__ == "__main__":
    main()
