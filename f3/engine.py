"""F3 uses the original BF16 forward and a full-precision AdamW state."""

from collections import Counter
import re
import torch
import torch.distributed as dist

STREAM = re.compile(
    r"llm\.(?:layers\.\d+\.(?:attn\.[qkvo]_proj|pre_attention_norms|pre_ffw_norms|mlps)|final_norms)\.([12])\."
)
COUNTS = dict(action=430098464, tactile=432133120, head=291968)


def group(name):
    mat = STREAM.match(name)
    if mat:
        return ("action", "tactile")[int(mat[1]) - 1]
    if name.startswith(("action_in_proj.", "action_out_proj.", "time_mlp_in.", "time_mlp_out.")):
        return "action"
    if name.startswith("tactile_expert_"):
        return "tactile"
    if name.startswith("head."):
        return "head"
    return "frozen"


def attach(p, head):
    m = p._model
    assert not m.training and not any(x.requires_grad for x in m.parameters())
    head = head.to(p._device)
    params = {k: v.requires_grad_(True) for k, v in m.named_parameters() if group(k) != "frozen"}
    assert all(x.dtype == torch.bfloat16 for x in params.values())
    params.update({"head." + k: v for k, v in head.named_parameters()})
    counts = Counter()
    for k, v in params.items():
        counts[group(k)] += v.numel()
    print(
        "PARAMS",
        dict(counts),
        "frozen",
        sum(x.numel() for x in m.parameters() if not x.requires_grad),
        flush=True,
    )
    assert counts == dict(COUNTS, head=head.size), counts
    assert not any(x.requires_grad for x in m.tactile_encoder.parameters())
    return head, params


class Engine:
    def __init__(self, params, lr, clip):
        self.params = params
        self.clip = clip
        self.check_only = False
        self.master = {
            k: torch.nn.Parameter(v.detach().to(dtype=torch.float32, copy=True))
            for k, v in params.items()
        }
        self.device = next(iter(params.values())).device
        self.opt = torch.optim.AdamW(
            self.master.values(), lr=lr, weight_decay=0.0, fused=self.device.type == "cuda"
        )

    def begin(self):
        self.opt.zero_grad(set_to_none=True)

    def accumulate(self, value):
        value.backward()
        for k, x in self.params.items():
            if x.grad is None:
                continue
            m = self.master[k]
            if m.grad is None:
                m.grad = x.grad.detach().float()
            else:
                m.grad.add_(x.grad.detach())
            x.grad = None

    @torch.no_grad()
    def publish(self):
        for k, x in self.params.items():
            x.copy_(self.master[k])

    @torch.no_grad()
    def finish(self, logs, audit=False, action_only=False):
        # Global denominators are already in the scalar losses. SUM, never divide by world.
        seen = torch.tensor(
            [v.grad is not None for v in self.master.values()],
            device=self.device,
            dtype=torch.int32,
        )
        if dist.is_initialized():
            dist.all_reduce(seen)
            dist.all_reduce(logs)
            for v in self.master.values():
                if v.grad is None:
                    v.grad = torch.zeros_like(v)
                dist.all_reduce(v.grad)
        assert torch.isfinite(logs).all()
        missing = [k for k, n in zip(self.master, seen.tolist()) if not n]
        if missing:
            raise RuntimeError(f"Missing gradients on all ranks: {missing}")
        diag = {}
        if audit:
            for g in COUNTS:
                norms = torch.stack(
                    [v.grad.norm() for k, v in self.master.items() if group(k) == g]
                )
                diag[g] = dict(
                    norm=norms.norm().item(), nonzero=int((norms > 0).sum()), tensors=len(norms)
                )
                if action_only and g == "head":
                    assert diag[g]["norm"] == 0
                else:
                    assert diag[g]["norm"] > 0
        norm = torch.nn.utils.clip_grad_norm_(
            list(self.master.values()), self.clip, error_if_nonfinite=True
        )
        if not self.check_only:
            self.opt.step()
            self.publish()
        self.begin()
        return float(norm), diag

    def state(self):
        return dict(
            master={k: v.detach() for k, v in self.master.items()}, optimizer=self.opt.state_dict()
        )

    @torch.no_grad()
    def restore(self, state, verify=False):
        assert state["master"].keys() == self.master.keys()
        for k, v in self.master.items():
            y = state["master"][k]
            assert y.shape == v.shape and y.dtype == v.dtype
            v.copy_(y)
        self.opt.load_state_dict(state["optimizer"])
        self.publish()
        if verify:
            for k, v in self.master.items():
                assert torch.equal(v.cpu(), state["master"][k])
                assert torch.equal(v.to(self.params[k].dtype), self.params[k])
            actual = self.opt.state_dict()
            assert actual["param_groups"] == state["optimizer"]["param_groups"]
            for i, row in state["optimizer"]["state"].items():
                for k, v in row.items():
                    assert torch.equal(v, actual["state"][i][k].cpu())
