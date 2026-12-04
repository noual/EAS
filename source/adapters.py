"""Forkable, batched per-instance adapters for the POMO decoder (NACS).

An adapter state Phi is a plain dict holding, for every element of the model batch
(B = AUG_S x n_instances), its own adapter parameters AND its own Adam moments:

    Phi = {"kind": str, "scale": float,
           "params": {name: (B, ...) leaf tensor, requires_grad},
           "m": {name: tensor}, "v": {name: tensor}, "step": float}

Forking is a deep `clone()` of all of it, so a child can be adapted and thrown away
without touching its parent (NRPA forgetting). Adam is element-wise, so one batched
Adam over (B, ...) tensors is exactly B independent per-instance optimisers.

Adapter kinds (all applied to `out_concat`, d = HEAD_NUM * KEY_DIM, right before
`multi_head_combine`, i.e. the location of EAS-Lay's added layers):
    lora: x + (alpha / r) * (x @ A) @ Bm,  A ~ N(0, 1/r), Bm = 0  -> starts as identity
    lay : EAS-Lay's residual 2-layer block, same init as source/eas_lay.py -> identity
    emb : EAS-Emb, the per-instance copy of the encoder's `single_head_key` (no change to x)
"""
import math

import torch
import torch.nn.functional as F

from source.MODEL_HYPER_PARAMS import ACTOR_WEIGHT_DECAY, HEAD_NUM, KEY_DIM

D = HEAD_NUM * KEY_DIM
KINDS = ("lora", "lay", "emb")


def init_adapter(kind, batch_s, device, lora_r=8, lora_alpha=16.0, emb_key=None):
    """Fresh adapter + zero optimiser state. Random inits are drawn on the CPU (as in EAS-Lay)."""
    if kind == "lora":
        params = {
            "A": torch.randn(batch_s, D, lora_r) / math.sqrt(lora_r),  # N(0, 1/r)
            "Bm": torch.zeros(batch_s, lora_r, D),
        }
        scale = float(lora_alpha) / float(lora_r)
    elif kind == "lay":
        # Identical shapes and init to source/eas_lay.py (xavier on the full batched tensor).
        new = torch.zeros(batch_s, D, D)
        new_bias = torch.zeros(batch_s, 1, D)
        torch.nn.init.xavier_uniform_(new)
        torch.nn.init.xavier_uniform_(new_bias)
        params = {"new": new, "new_bias": new_bias,
                  "new_2": torch.zeros(batch_s, D, D), "new_bias_2": torch.zeros(batch_s, 1, D)}
        scale = 1.0
    elif kind == "emb":
        assert emb_key is not None
        params = {"key": emb_key.detach().clone().cpu()}
        scale = 1.0
    else:
        raise ValueError(f"unknown adapter kind {kind}")
    params = {k: v.to(device).requires_grad_(True) for k, v in params.items()}
    return {
        "kind": kind, "scale": scale, "params": params,
        "m": {k: torch.zeros_like(v) for k, v in params.items()},
        "v": {k: torch.zeros_like(v) for k, v in params.items()},
        "step": 0.0,
    }


def fork(phi, keep_optimizer_state=True):
    """Deep copy of adapter parameters AND optimiser state."""
    child = {
        "kind": phi["kind"], "scale": phi["scale"],
        "params": {k: v.detach().clone().requires_grad_(True) for k, v in phi["params"].items()},
        "m": {k: v.clone() for k, v in phi["m"].items()},
        "v": {k: v.clone() for k, v in phi["v"].items()},
        "step": phi["step"],
    }
    if not keep_optimizer_state:
        reset_optimizer_state(child)
    return child


def reset_optimizer_state(phi):
    for k in phi["m"]:
        phi["m"][k].zero_()
        phi["v"][k].zero_()
    phi["step"] = 0.0


def param_list(phi):
    return list(phi["params"].values())


def apply_adapter(phi, x):
    """x: (B, G, D) output of the frozen multi-head attention (no grad)."""
    kind, p = phi["kind"], phi["params"]
    if kind == "lora":
        return x + phi["scale"] * torch.matmul(torch.matmul(x, p["A"]), p["Bm"])
    if kind == "lay":
        h = F.relu(torch.matmul(x, p["new"]) + p["new_bias"].expand_as(x))
        out = torch.matmul(h, p["new_2"]) + p["new_bias_2"].expand_as(x)
        return out + x
    return x  # emb: acts on the single-head key instead


@torch.no_grad()
def adam_step(phi, grads, lr, weight_decay=ACTOR_WEIGHT_DECAY, betas=(0.9, 0.999), eps=1e-8):
    """Functional Adam, op-for-op identical to torch.optim.Adam(foreach=False) (torch 2.x,
    L2 weight decay, no amsgrad), with the state stored in Phi so that it forks with it."""
    beta1, beta2 = betas
    phi["step"] += 1.0
    step = phi["step"]
    bias_correction1 = 1 - beta1 ** step
    bias_correction2 = 1 - beta2 ** step
    step_size = lr / bias_correction1
    bias_correction2_sqrt = bias_correction2 ** 0.5
    for (name, param), grad in zip(phi["params"].items(), grads):
        if weight_decay != 0:
            grad = grad.add(param, alpha=weight_decay)
        exp_avg, exp_avg_sq = phi["m"][name], phi["v"][name]
        exp_avg.lerp_(grad, 1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad.conj(), value=1 - beta2)
        denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
        param.addcdiv_(exp_avg, denom, value=-step_size)


@torch.no_grad()
def merge_into(phi, child, tau):
    """Reptile-style pull of the parent's adapter weights toward the child's (params only)."""
    if child is phi:
        return
    for k, p in phi["params"].items():
        p.add_(tau * (child["params"][k] - p))


def snapshot(phi):
    """Detached copy of everything, for tests (bit-identity checks)."""
    return {
        "params": {k: v.detach().clone() for k, v in phi["params"].items()},
        "m": {k: v.clone() for k, v in phi["m"].items()},
        "v": {k: v.clone() for k, v in phi["v"].items()},
        "step": phi["step"],
    }


def snapshots_equal(a, b):
    if a["step"] != b["step"]:
        return False
    for part in ("params", "m", "v"):
        for k in a[part]:
            if not torch.equal(a[part][k], b[part][k]):
                return False
    return True
