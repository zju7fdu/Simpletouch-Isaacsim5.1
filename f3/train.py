"""One predeclared pass per arm on one four- or eight-GPU host. No simulator or Ray launcher."""

import gc, os, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist
from audit import WORK, BASE, Factor, order, read, save
from network import SEED, LR, AUX, HEADS, ActionCondition, policy, losses
from engine import Engine, attach, group
from evaluate import evaluate
from probe import probe
from receipts import digest, outputs, verify
from distributed_test import check_optimizer
from hardware import check_hardware
from schedule import MAIN, PLANS, WORLD

OUT = WORK / "results"
RANK = int(os.environ.get("LOCAL_RANK", 0))
STEPS = 43


def sync():
    dist.barrier()


def persist(path, obj):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def signed(mode):
    return dict(
        method=mode,
        seed=SEED,
        lr=LR,
        steps=STEPS if mode in HEADS else 0,
        global_batch=8,
        aux=0.0 if mode == "action_only" else AUX,
        clip=1.0,
        world=WORLD,
        data=digest(WORK / "manifest.sha256"),
        audit=digest(WORK / "audit.json"),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        jaw_weight=read(WORK / "audit.json")["jaw_weight"],
        base=(BASE / "s0.sha256").read_text().split()[0],
    )


def update(p, head, eng, ds, batch, step, stats):
    assert [ds.rows[k]["seg"] for k in batch] == ["RR", "RF", "FR", "FF"] * 2
    logs = torch.zeros(4, device=p._device)
    action_only = getattr(head, "mode", None) == "action_only"
    eng.begin()
    # RR indices 0 and 4 fall on rank 0 (four GPUs), or ranks 0 and 4 (eight GPUs).
    # Engine fills missing local gradients with zero and SUMs global means.
    for j in range(RANK, 8, WORLD):
        s = ds[batch[j]]
        la, lf, arm, jaw = losses(p, head, s, SEED + 8 * step + j, stats)
        assert (la is not None) == (j % 4 == 0)
        # A zero coefficient keeps the same graph and distributed parameter order.
        value = (0.0 if action_only else AUX) * lf / 8
        logs[1] += lf.detach() / 8
        if la is not None:
            value = la / 2 + value
            logs[0] += la.detach() / 2
            logs[2] += arm.detach() / 2
            logs[3] += jaw.detach() / 2
        eng.accumulate(value)
    norm, diag = eng.finish(logs, audit=step == 0, action_only=action_only)
    a, f, b, c = logs.tolist()
    assert abs(a - (7 * b + stats["jaw_weight"] * c) / 8) < 1e-5 * max(1.0, a)
    return dict(step=step + 1, action=a, future=f, arm=b, jaw=c, norm=norm, diagnostic=diag)


def fit(p, head, params, stats, folder, sig):
    eng = Engine(params, LR, 1.0)
    ds = Factor("train")
    plan = order(ds)
    assert plan == stats["order"] and len(plan) == STEPS
    checkpoints = [folder / f"resume-{i}.pt" for i in range(2)]
    cp = None
    progress = folder / "progress.json"
    history = []
    if progress.exists():
        pointer = read(progress)
        assert pointer["signature"] == sig
        cp = folder / pointer["checkpoint"]
        assert cp in checkpoints
        if not RANK:
            assert digest(cp) == pointer["sha256"], "Checkpoint digest mismatch"
        sync()
        state = torch.load(cp, map_location="cpu", weights_only=True, mmap=True)
        assert state["signature"] == sig
        history = state["history"]
        assert pointer["history"] == history
        assert [r["step"] for r in history] == list(range(1, len(history) + 1))
        assert 0 < len(history) <= STEPS
        assert len(state["optimizer"]["state"]) == len(params)
        assert all(int(v["step"]) == len(history) for v in state["optimizer"]["state"].values())
        eng.restore(state)
        del state
    elif (
        any(path.exists() for path in checkpoints)
        or (folder / "fit.json").exists()
        or (folder / "experts.pt").exists()
    ):
        raise RuntimeError("Missing checkpoint for prior run; refusing to restart")
    sync()
    for i in range(len(history), STEPS):
        step_start = time.monotonic()
        row = update(p, head, eng, ds, plan[i], i, stats)
        history.append(row)
        if not RANK:
            print(
                sig["method"],
                row,
                "update_seconds",
                round(time.monotonic() - step_start, 3),
                flush=True,
            )
        if i + 1 in (1, 10, 20, 30, 40, 43):
            if not RANK:
                # Switch the hash + checkpoint pointer atomically. Keep the previous
                # verified slot until this write has been committed.
                previous = cp
                cp = checkpoints[int(previous == checkpoints[0])]
                persist(cp, dict(signature=sig, history=history, **eng.state()))
                save(
                    progress,
                    dict(signature=sig, history=history, checkpoint=cp.name, sha256=digest(cp)),
                )
                if previous is not None:
                    previous.unlink()
            sync()
    if not RANK:
        save(folder / "fit.json", dict(signature=sig, history=history))
    del eng
    gc.collect()
    torch.cuda.empty_cache()


def load_candidate(p, path, expected=None, verify=False):
    """Load the trained experts on top of S0. The auxiliary head is offline only."""
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    sig = state["signature"]
    assert sig["method"] in HEADS and sig["base"] == (BASE / "s0.sha256").read_text().split()[0]
    if expected is not None:
        assert sig == expected
    if verify:
        head, params = verify
    else:
        head, params = attach(p, ActionCondition(sig["method"]))
    assert state["weights"].keys() == params.keys()
    with torch.no_grad():
        for k, v in params.items():
            x = state["weights"][k]
            assert v.shape == x.shape and v.dtype == x.dtype
            if verify:
                assert torch.equal(v, x.to(v.device)), k
            v.copy_(x)
    p._model.requires_grad_(False)
    head.requires_grad_(False)
    return head


@torch.no_grad()
def changed_weights(weights, initial):
    # FP32 master updates can disappear when published to the BF16 model.
    report = {}
    for k, v in initial.items():
        a = weights[k]
        entry = report.setdefault(group(k), dict(changed=0, total=0))
        entry["changed"] += int(torch.count_nonzero(a != v))
        entry["total"] += v.numel()
    return report


def run_arm(p, stats, mode, initial):
    folder = OUT / mode
    sig = signed(mode)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "complete.json"
    if done.exists():
        receipt = read(done)
        assert receipt["signature"] == sig
        if not RANK:
            verify(folder, sig)
            print("Verified completed group", mode, flush=True)
        sync()
        return
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    head = None
    files = outputs(mode)
    if mode in HEADS:
        torch.manual_seed(1218)
        head, params = attach(p, ActionCondition(mode))
        frozen = {k: x._version for k, x in p._model.named_parameters() if not x.requires_grad}
        fit(p, head, params, stats, folder, sig)
        assert frozen == {
            k: x._version for k, x in p._model.named_parameters() if not x.requires_grad
        }
        name = folder / "experts.pt"
        if not RANK:
            weights = {k: v.detach().cpu() for k, v in params.items()}
            if mode == "action_only":
                torch.manual_seed(1218)
                ref = ActionCondition(mode)
                assert all(torch.equal(weights["head." + k], x) for k, x in ref.named_parameters())
                assert torch.equal(
                    weights["tactile_expert_out_proj.weight"],
                    initial["tactile_expert_out_proj.weight"],
                )
            save(folder / "changes.json", changed_weights(weights, initial))
            persist(name, dict(signature=sig, weights=weights))
            del weights
        sync()
        # All ranks compare with rank zero's serialized endpoint before scoring.
        load_candidate(p, name, sig, verify=(head, params))
    evaluate(p, head, stats, folder, RANK, WORLD, sync)
    peak = torch.tensor(
        [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()], device=p._device
    )
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if not RANK:
        receipt = dict(
            signature=sig,
            peak_bytes=peak.tolist(),
            elapsed_seconds=time.monotonic() - start,
            files={k: digest(folder / k) for k in files},
        )
        save(done, receipt)
        print("Verified endpoint", mode, receipt["elapsed_seconds"], peak.tolist(), flush=True)
    sync()


def main():
    assert __debug__ and sys.argv[1] in ("check", *PLANS)
    assert int(os.environ["WORLD_SIZE"]) == WORLD and int(os.environ["RANK"]) == RANK
    card = check_hardware(RANK)[0]
    dist.init_process_group("nccl", timeout=timedelta(minutes=45))
    try:
        probe_sum = torch.tensor([RANK + 1], device=f"cuda:{RANK}")
        dist.all_reduce(probe_sum)
        assert probe_sum.item() == WORLD * (WORLD + 1) // 2
        check_optimizer(RANK, f"cuda:{RANK}")
        stats = read(WORK / "audit.json")
        p = policy(f"cuda:{RANK}")
        if sys.argv[1] == "check":
            result = probe(p, stats)
            # Exercise real sparse gradients, distributed SUM, BF16 -> FP32
            # masters and clipping. Do not call AdamW.step on model parameters.
            versions = [x._version for x in p._model.parameters()]
            torch.manual_seed(1218)
            head, params = attach(p, ActionCondition("early"))
            ds = Factor("train")
            eng = Engine(params, LR, 1.0)
            eng.check_only = True
            result["global_batch"] = update(p, head, eng, ds, order(ds)[0], 0, stats)
            assert not eng.opt.state and versions == [x._version for x in p._model.parameters()]
            result["peak_allocated"] = torch.cuda.max_memory_allocated()
            save(
                WORK / f"check{RANK}.json", dict(**result, hardware=card, signature=signed("check"))
            )
            sync()
            if not RANK:
                print(
                    f"PASS {WORLD} x {card['name']}, NCCL, S0, all suffixes, full batch gradients, zero updates"
                )
            return
        assert read(WORK / f"check{RANK}.json")["signature"] == signed("check")
        initial = {
            k: x.detach().cpu().clone()
            for k, x in p._model.named_parameters()
            if group(k) != "frozen"
        }
        if sys.argv[1].startswith("control-") or sys.argv[1] == "ablation":
            if not RANK:
                for mode in MAIN:
                    verify(OUT / mode, signed(mode))
            sync()
        for mode in PLANS[sys.argv[1]]:
            with torch.no_grad():
                for k, x in p._model.named_parameters():
                    if k in initial:
                        x.copy_(initial[k])
            p._model.requires_grad_(False)
            run_arm(p, stats, mode, initial)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
