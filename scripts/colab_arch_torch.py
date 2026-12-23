"""PyTorch 1-to-1 port of phase4_arch.py for Colab GPU training & evaluation.

Frozen BF16 Gemma 4 E4B-IT backbone, FP32 trainable parameters, BF16 forward activations.
Exact parameter counts: C0=11,812,864 | A1=11,970,560 | A2=11,801,600.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

COUNTS = {"C0": 11812864, "A1": 11970560, "A2": 11801600}
WIDTH = 2560


def _uniform(dim: int, out: int, gen: torch.Generator | None = None) -> nn.Parameter:
    bound = dim ** -0.5
    t = torch.empty((dim, out), dtype=torch.float32)
    t.uniform_(-bound, bound, generator=gen)
    return nn.Parameter(t)


def _mul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.matmul(x, w.to(dtype=x.dtype))


class LowRank(nn.Module):
    def __init__(self, linear: nn.Linear, gen: torch.Generator | None = None):
        super().__init__()
        self.original = linear
        out, dim = linear.weight.shape
        self.left = _uniform(dim, 16, gen)
        self.output = nn.Parameter(torch.zeros((16, out), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.original(x) + _mul(_mul(x, self.left), self.output)


class Depth(nn.Module):
    def __init__(self, gen: torch.Generator | None = None):
        super().__init__()
        self.router = nn.Parameter(torch.zeros((WIDTH, 14), dtype=torch.float32))
        self.down = _uniform(WIDTH, 160, gen)
        self.output = nn.Parameter(torch.zeros((160, WIDTH), dtype=torch.float32))

    def forward(self, x: torch.Tensor, early: torch.Tensor) -> torch.Tensor:
        # precise FP32 softmax matching mx.softmax(..., precise=True)
        scores = torch.softmax(_mul(x, self.router).float(), dim=-1).to(dtype=x.dtype)
        mixed = torch.matmul(scores.unsqueeze(-2), early).squeeze(-2)
        return _mul(_mul(mixed, self.down), self.output)


class Specialist(nn.Module):
    def __init__(self, gen: torch.Generator | None = None):
        super().__init__()
        self.router = nn.Parameter(torch.zeros((WIDTH, 1), dtype=torch.float32))
        self.gate = _uniform(WIDTH, 768, gen)
        self.up = _uniform(WIDTH, 768, gen)
        self.output = nn.Parameter(torch.zeros((768, WIDTH), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch = F.silu(_mul(x, self.gate)) * _mul(x, self.up)
        return torch.sigmoid(_mul(x, self.router)) * _mul(branch, self.output)


class History:
    def __init__(self):
        self.early: list[torch.Tensor] | torch.Tensor = []


class ResidualLayer(nn.Module):
    def __init__(self, block: nn.Module, index: int, history: History | None, gen: torch.Generator | None = None):
        super().__init__()
        self.original = block
        self.index = index
        self.history = history
        if hasattr(block, "attention_type"):
            self.attention_type = block.attention_type
        if hasattr(block, "layer_type"):
            self.layer_type = block.layer_type
        if history is None:
            self.branch = Specialist(gen)
        elif index >= 14:
            self.branch = Depth(gen)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.original, name)

    def forward(self, *args, **kwargs):
        out = self.original(*args, **kwargs)
        is_tuple = isinstance(out, tuple)
        x = out[0] if is_tuple else out
        if self.history is None:
            x = x + self.branch(x)
        elif self.index < 14:
            if self.index == 0:
                self.history.early = []
            self.history.early.append(x)
            if self.index == 13:
                self.history.early = torch.stack(self.history.early, dim=-2)
        else:
            x = x + self.branch(x, self.history.early)
            if self.index == 27:
                self.history.early = []
        if is_tuple:
            return (x,) + out[1:]
        return x


def get_text_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        lm = model.language_model
        return lm.model if hasattr(lm, "model") else lm
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise AttributeError(f"Cannot locate language_model layers on {type(model)}")


def attach(model: nn.Module, arm: str, seed: int = 41219) -> nn.Module:
    assert arm in COUNTS, f"Unknown arm: {arm}"
    for p in model.parameters():
        p.requires_grad_(False)
    tm = get_text_model(model)
    assert len(tm.layers) == 42, f"Expected 42 layers, got {len(tm.layers)}"
    device = next(tm.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    history = History() if arm == "A1" else None
    for i in range(len(tm.layers)):
        layer = tm.layers[i]
        if arm == "C0" and 14 <= i <= 27:
            attn_keys = ["q_proj", "o_proj"] + (["k_proj", "v_proj"] if i < 24 else [])
            for mod, keys in [(layer.self_attn, attn_keys), (layer.mlp, ["gate_proj", "up_proj", "down_proj"])]:
                for k in keys:
                    lr = LowRank(getattr(mod, k), gen).to(device=device)
                    setattr(mod, k, lr)
        elif (arm == "A1" and i <= 27) or (arm == "A2" and i in (16, 24)):
            wrapped = ResidualLayer(layer, i, history, gen)
            if hasattr(wrapped, "branch"):
                wrapped.branch.to(device=device)
            tm.layers[i] = wrapped
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    total = sum(p.numel() for p in trainable.values())
    assert total == COUNTS[arm], f"{arm}: expected {COUNTS[arm]}, got {total}"
    assert all(p.dtype == torch.float32 for p in trainable.values())
    return model


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_adapter_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(state.keys()) == set(trainable.keys()), (
        f"Key mismatch: missing={set(trainable)-set(state)}, extra={set(state)-set(trainable)}"
    )
    with torch.no_grad():
        for k, p in trainable.items():
            assert state[k].shape == p.shape and state[k].dtype == p.dtype
            p.copy_(state[k].to(device=p.device))
