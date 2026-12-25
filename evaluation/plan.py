"""Create an independent plan. No simulator imports or private evaluation state."""

import argparse
import hashlib
import json
from pathlib import Path
from contract import PROTOCOL, read_plan, require


def model_hash(root):
    weight = root / "actor/model_state_dict/full_weights.pt"
    marker = json.loads((root / "_SUCCESS").read_bytes())
    require(
        marker["bundle_type"] == "inference" and marker["step"] == 20000,
        "expected exported step 20000",
    )
    with weight.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("path", type=Path)
    ap.add_argument("--seeds", required=True, type=int, nargs="+")
    ap.add_argument("--fm-seed", required=True, type=int)
    args = ap.parse_args()
    weight = model_hash(args.checkpoint)
    payload = dict(
        protocol=PROTOCOL, checkpoint_sha256=weight, seeds=args.seeds, fm_seed=args.fm_seed
    )
    raw = (json.dumps(payload, indent=2) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    import tempfile

    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp) / "plan.json"
        tmp.write_bytes(raw)
        read_plan(tmp, digest, weight)
    with args.path.open("xb") as f:
        f.write(raw)
    print(digest)
