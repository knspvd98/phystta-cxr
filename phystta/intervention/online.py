from __future__ import annotations

from typing import List, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .eraser import BaseEraser, SteeringEraser, load_eraser


class MixtureEraserAdaptor(nn.Module):
    def __init__(self, erasers: List[BaseEraser], weight_net: nn.Module):
        super().__init__()
        self.erasers = nn.ModuleList(erasers)
        self.weight_net = weight_net

    def forward(self, z: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if scores is None:
            raise RuntimeError("MixtureEraserAdaptor requires shift scores.")
        weights = torch.softmax(self.weight_net(scores), dim=-1)
        outs = []
        for eraser in self.erasers:
            outs.append(eraser(z))
        stacked = torch.stack(outs, dim=-1)
        return (stacked * weights.unsqueeze(1)).sum(dim=-1)


class FastSteeringAdaptor(nn.Module):
    def __init__(
        self,
        steering_eraser: SteeringEraser,
        probe_w: torch.Tensor,
        head_w: Optional[torch.Tensor],
        ridge_lambda: float = 1e-2,
        guard_eps: float = 0.01,
    ):
        super().__init__()
        self.eraser = steering_eraser
        if not math.isfinite(ridge_lambda) or ridge_lambda <= 0 or not math.isfinite(guard_eps) or guard_eps < 0:
            raise ValueError("ridge_lambda must be finite and positive and guard_eps finite and nonnegative")
        V = steering_eraser.V.detach()
        dtype = torch.float64 if V.dtype == torch.float64 else torch.float32
        self.register_buffer("probe_w", probe_w.detach().to(device=V.device, dtype=dtype).clone())
        head = None if head_w is None else torch.atleast_2d(head_w.detach()).to(self.probe_w).clone()
        self.register_buffer("head_w", head, persistent=False)
        self.ridge_lambda = ridge_lambda
        self.guard_eps = guard_eps

        V = V.to(dtype)
        w = V.T @ self.probe_w
        system = torch.outer(w, w)
        if head is not None:
            projected_head = head @ V
            system = system + projected_head.T @ projected_head
        system = system + ridge_lambda * torch.eye(system.shape[0], device=system.device, dtype=dtype)
        self.register_buffer("system", system)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        legacy = prefix + "A_inv"
        if legacy in state_dict and prefix + "system" not in state_dict:
            inverse = state_dict.pop(legacy)
            inverse = inverse.to(self.system)
            identity = torch.eye(inverse.shape[0], device=inverse.device, dtype=inverse.dtype)
            state_dict[prefix + "system"] = torch.linalg.solve(inverse, identity)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        dtype = torch.float64 if self.system.dtype == torch.float64 else torch.float32
        V = self.eraser.V.detach().to(dtype)
        w = self.probe_w.to(dtype)
        rhs = (z.to(dtype) @ w).unsqueeze(1) * (V.T @ w)
        alpha = torch.linalg.solve(self.system.to(dtype), rhs.T).T
        delta = alpha @ V.T
        if self.head_w is not None:
            # Limit each sample's change under the supplied linear head.
            shift = (delta @ self.head_w.to(dtype).T).abs().amax(dim=-1, keepdim=True)
            scale = self.guard_eps / shift.clamp_min(torch.finfo(dtype).tiny)
            delta = delta * torch.where(shift <= self.guard_eps, 1, scale)
        return (z.to(dtype) - delta).to(z.dtype)


class EntropySteeringAdaptor(nn.Module):
    def __init__(self, steering_eraser: SteeringEraser, head: nn.Module, steps: int = 10, lr: float = 1e-2, guard_eps: float = 0.01):
        super().__init__()
        self.eraser = steering_eraser
        self.head = head
        if steps < 0 or not math.isfinite(lr) or lr <= 0 or not math.isfinite(guard_eps) or guard_eps < 0:
            raise ValueError("Invalid entropy steering steps, learning rate or penalty tolerance")
        self.steps = steps
        self.lr = lr
        self.guard_eps = guard_eps

    @torch.inference_mode(False)
    @torch.enable_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z.detach().clone()
        V = self.eraser.V.detach().clone()
        alpha = z.new_zeros((z.shape[0], V.shape[1]), requires_grad=True)
        flags = [(module, module.training) for module in self.head.modules()]
        self.head.eval()
        try:
            with torch.no_grad():
                logits0 = self.head(z).detach()
            for _ in range(self.steps):
                logits = self.head(z - alpha @ V.T)
                if logits.dtype in {torch.float16, torch.bfloat16}:
                    logits = logits.float()
                probs = torch.sigmoid(logits)
                entropy = probs * F.softplus(-logits) + (1 - probs) * F.softplus(logits)
                change = (logits - logits0).square().mean(dim=1)
                loss = (entropy.mean(dim=1) + F.relu(change - self.guard_eps)).sum()
                (gradient,) = torch.autograd.grad(loss, alpha)
                alpha = (alpha - self.lr * gradient).detach().requires_grad_()
        finally:
            for module, training in flags:
                module.training = training
        return z - alpha.detach() @ V.T


def load_eraser_bank(paths: List[str]) -> List[BaseEraser]:
    erasers = []
    for p in paths:
        erasers.append(load_eraser(p))
    return erasers
