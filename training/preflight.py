"""Match the original loader + model using real training data only, no optimizer or simulation."""

import os, sys, json, math, hashlib
from pathlib import Path
import torch
import hydra
from omegaconf import OmegaConf
from rlinf.models.embodiment.openpi_pytorch import get_model, resolve_pi0_config
from rlinf.data.datasets.openpi_pytorch import build_openpi_pytorch_sft_dataloader
from rlinf.utils.tactile_cache_policy import validate_training_future_cache_config
from rlinf.config import validate_sft_cfg, validate_fsdp_cfg
from examples.sft.train_vla_sft import FSDPVlaSftWorker

S = Path(os.environ["S0"])
mode = sys.argv[1]
assert mode in ("check", "probe", "audit")
overrides = sys.argv[2:]
with hydra.initialize_config_dir(version_base="1.1", config_dir=str(S / "src/examples/sft/config")):
    cfg = hydra.compose(config_name="simpletac_univtac", overrides=overrides)
assert cfg.actor.global_batch_size == 64 and cfg.actor.micro_batch_size == 8
assert cfg.runner.max_steps == cfg.actor.optim.total_training_steps == 20000
assert cfg.data.task == "insert_hole" and cfg.data.episode_end == 49 and cfg.data.episode_start == 0
assert cfg.actor.optim.lr_warmup_steps == 1000 and cfg.actor.optim.lr == 5e-5
cfg = validate_sft_cfg(cfg)
cfg.actor = validate_fsdp_cfg(cfg.actor)
validate_training_future_cache_config(cfg)
modelcfg = resolve_pi0_config(cfg.actor.model)
assert modelcfg.tactile_preprocess_profile == os.environ["PROFILE"]
assert modelcfg.tactile_expert_wam_mode == "fast" and modelcfg.tactile_expert_enabled
assert modelcfg.tactile_encoder_frozen and modelcfg.tactile_expert_future_loss_weight == 0.01
assert modelcfg.tactile_expert_init_mode == "random"
print(
    "Resolved SFT",
    cfg.actor.fsdp_config.sharding_strategy,
    cfg.actor.micro_batch_size,
    cfg.actor.optim.lr_scheduler,
)
from scripts.simpletouch.checkpoint import build_training_fingerprint, validate_resume_checkpoint
from torch.utils.tensorboard import SummaryWriter
from scripts.simpletouch.export_checkpoint import export_checkpoint

assert cfg.cluster.component_placement["actor,env,rollout"] == "0-3"
assert cfg.actor.global_batch_size // (cfg.actor.micro_batch_size * 4) == 2
assert cfg.data.camera_type == "head"
assert cfg.runner.save_interval == 5000
assert cfg.actor.model.openpi.tactile_expert_future_pool_grid == 6
assert cfg.actor.model.openpi.tactile_expert_future_stride == 5
assert cfg.actor.model.openpi.tactile_expert_tail_supervision_mode == "repeat"
rows = json.loads((S / "index/streams.json").read_bytes())
assert [i["source_id"] for i in rows] == [*range(40), *range(50, 60)]
assert all(i["id"] == j and i["result"] == "success" for j, i in enumerate(rows))
assert sum(i["frames"] for i in rows) == 9647
fingerprint = build_training_fingerprint(cfg, world_size=4)
(S / "audit/fingerprint.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
if cfg.runner.resume_dir:
    validate_resume_checkpoint(
        cfg.runner.resume_dir,
        cfg,
        current_world_size=4,
        requested_total_steps=20000,
        verify_mode="full",
    )
if mode == "check":
    assert torch.cuda.device_count() >= 4
    cards = [torch.cuda.get_device_properties(j) for j in range(4)]
    print("Training GPUs", [(g.name, g.total_memory) for g in cards])
    assert all(g.major >= 8 and g.total_memory > 75 * 1024**3 for g in cards)
elif mode == "probe":
    assert torch.cuda.is_available()
cfg.data.num_workers = 0
if mode == "probe":
    cfg.actor.micro_batch_size = 1
loader, info = build_openpi_pytorch_sft_dataloader(cfg, 4, 0, cfg.data.train_data_paths, False)
batch = next(iter(loader))
print("Loader rank0", len(loader), type(batch))
obs, actions, mask = batch
print("Action targets", tuple(actions.shape), "state", tuple(obs.state.shape))
assert actions.shape == (cfg.actor.micro_batch_size, 50, 32)
assert obs.state.shape == (cfg.actor.micro_batch_size, 32)
assert torch.isfinite(actions).all() and torch.isfinite(obs.state).all()
assert not actions[..., 8:].count_nonzero() and mask is None
if mode != "probe":
    print("PASS native training batch, items=", actions.shape[0], "updates=0")
    sys.exit(0)
torch.manual_seed(42)
model = get_model(cfg.actor.model, torch_dtype=torch.bfloat16)
model.eval()
counts = dict(
    total=sum(p.numel() for p in model.parameters()),
    trained=sum(p.numel() for p in model.parameters() if p.requires_grad),
)
assert not any(p.requires_grad for p in model.model.tactile_encoder.parameters())
assert any(p.requires_grad for k, p in model.named_parameters() if "mlps.2." in k)
assert any(p.requires_grad for k, p in model.named_parameters() if "mlps.1." in k)
assert any(p.requires_grad for k, p in model.named_parameters() if "mlps.0." in k)
print("Loaded upstream parameters", counts)
model = model.to("cuda")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    result = model(data=batch)
vals = {k: float(v.detach()) for k, v in result.items() if torch.is_tensor(v) and v.numel() == 1}
print("Losses", vals)
assert all(math.isfinite(x) for x in vals.values())
assert math.isclose(
    vals["loss"], vals["action_loss"] + 0.01 * vals["tactile_expert_future_loss"], rel_tol=1e-4
)
receipt = dict(
    input="5.1 train only, rank 0 of 4, single item",
    updates=0,
    gpu=torch.cuda.get_device_name(),
    max_allocated=torch.cuda.max_memory_allocated(),
    values=vals,
    params=counts,
    overrides=overrides,
)
(S / "audit/probe.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("PASS fixed training example, zero updates")
