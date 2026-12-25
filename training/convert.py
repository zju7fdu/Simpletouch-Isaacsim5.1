"""Verify all source objects against the prior GCS inventory before original SimpleTouch conversion."""

from pathlib import Path
import sys, os, json, hashlib, base64, google_crc32c

root = Path(os.environ["S0"])
src = root / "assets/pi05_base"
items = json.load(open(Path(__file__).resolve().parents[1] / "configs/pi05.json"))["items"]
assert len(items) == 20
for r in items:
    p = src / Path(r["name"]).relative_to("checkpoints/pi05_base")
    assert p.stat().st_size == int(r["size"])
    crc = google_crc32c.Checksum()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            crc.update(b)
    assert base64.b64encode(crc.digest()).decode() == r["crc32c"], p
    print("GCS CRC32C", p.name, flush=True)

from rlinf.utils.ckpt_convertor.openpi import jax2new as j
import torch

torch.set_num_threads(4)
out = root / "base"
out.mkdir(exist_ok=True)
params = j._load_jax_params(src)
print("RESTORED", list(params))
merged = {}
for part in (
    j.convert_siglip(params),
    j.convert_llm(params, True),
    j.convert_projections(params, True),
):
    for k, v in part.items():
        assert k not in merged and torch.isfinite(v).all()
        merged[k] = v.contiguous()
del params, part
assert "action_in_proj.weight" in merged and not any(k.startswith("tactile") for k in merged)
print("merged", len(merged), sum(a.numel() for a in merged.values()))
j.save_safetensors(merged, out / "model.safetensors")
j.write_config_json(
    dict(
        action_dim=32,
        action_horizon=50,
        max_token_len=200,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        pi05=True,
        dtype="bfloat16",
    ),
    out,
)
from safetensors import safe_open

with safe_open(str(out / "model.safetensors"), framework="pt") as f:
    assert set(f.keys()) == set(merged)
    for k, v in merged.items():
        assert torch.equal(v, f.get_tensor(k)), k
print(
    "CONVERTED", hashlib.file_digest((out / "model.safetensors").open("rb"), "sha256").hexdigest()
)
