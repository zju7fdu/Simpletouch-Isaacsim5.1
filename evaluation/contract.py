"""S0-only protocol, shared by the supervisor and both Python environments."""

import hashlib
import json
from pathlib import Path

TASK = "insert_hole"
PROMPT = "insert the stick to the hole."
PROTOCOL = "simpletouch-51-hole-h25-public-v1"
PROFILE = "s0_isaac51_insert_hole_rgb_v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_plan(path, digest, expected_weight):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "manifest digest mismatch")
    plan = json.loads(raw)
    require(set(plan) == {"protocol", "checkpoint_sha256", "seeds", "fm_seed"}, "manifest fields")
    require(
        plan["protocol"] == PROTOCOL and plan["checkpoint_sha256"] == expected_weight,
        "wrong protocol/model",
    )
    ids = plan["seeds"]
    require(
        isinstance(ids, list) and ids and all(type(s) is int and 0 <= s < 2**31 for s in ids),
        "explicit nonempty ordered integer seed list required",
    )
    require(len(set(ids)) == len(ids), "duplicate seed")
    require(not set(ids).intersection(range(18261201, 18261225)), "reserved research seeds")
    require(not set(ids).intersection(range(51224001, 51224101)), "reserved research seeds")
    require(type(plan["fm_seed"]) is int and 0 <= plan["fm_seed"] < 2**31, "invalid FM seed")
    return plan


def handshake(meta, ckpt, nonce):
    require(meta.get("session") == nonce, "service metadata mismatch: session")
    fp = json.loads((ckpt / "_SUCCESS").read_text())["inference_fingerprint"]
    profile = fp["model"]["openpi"]["tactile_preprocess"]
    require(profile["profile_id"] == PROFILE, "unexpected S0 T3 profile")
    expected = dict(
        task=TASK,
        camera_type="head",
        use_tactile=True,
        action_horizon=50,
        action_dim=8,
        model_action_dim=32,
        num_steps=10,
        pi05=True,
        tactile_preprocess=profile,
        norm_stats_sha256=fp["data"]["norm_stats_sha256"],
        tokenizer_sha256=fp["data"]["tokenizer_sha256"],
        session=nonce,
        checkpoint=str(ckpt / "actor/model_state_dict/full_weights.pt"),
    )
    for k, v in expected.items():
        require(meta.get(k) == v, f"service metadata mismatch: {k}")


def summary(ids, results):
    n = len(ids)
    ok = sum(x["outcome"] == "success" for x in results)
    errors = sum(x["outcome"] == "error" for x in results)
    done = len(results) - errors
    return dict(
        planned=n,
        attempted=len(results),
        completed=done,
        errors=errors,
        remaining=ids[len(results) :],
        successes=ok,
        episodes=results,
        success_rate=ok / n if n and done == n else None,
    )
