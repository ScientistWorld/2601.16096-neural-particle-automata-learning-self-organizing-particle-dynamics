"""Neural Particle Automata for PointMNIST classification.

This is a faithful PyTorch implementation of the paper's local NPA update
rule. It uses dense pairwise tensors rather than the paper's custom hash-grid
CUDA kernels, so it is intended for reduced-scale reproduction runs.
"""

from __future__ import annotations

import torch
from torch import nn


def _poly6_weight(r: torch.Tensor, eps: float) -> torch.Tensor:
    dist2 = (r * r).sum(dim=-1)
    inside = dist2 < eps * eps
    z = 4.0 / (torch.pi * eps**8)
    w = z * torch.clamp(eps * eps - dist2, min=0.0) ** 3
    return torch.where(inside, w, torch.zeros_like(w))


def _spiky_grad(r: torch.Tensor, eps: float) -> torch.Tensor:
    dist = torch.linalg.norm(r, dim=-1, keepdim=True)
    inside = (dist > 1e-8) & (dist < eps)
    z = 10.0 / (torch.pi * eps**5)
    grad = z * torch.clamp(eps - dist, min=0.0) ** 2 * r / (dist + 1e-8)
    return torch.where(inside, grad, torch.zeros_like(grad))


def _log_scale(v: torch.Tensor, eta: float = 1e-6) -> torch.Tensor:
    mag = torch.linalg.norm(v, dim=-1, keepdim=True)
    return torch.log1p(mag) * v / (mag + eta)


def sph_perception(
    x: torch.Tensor,
    state: torch.Tensor,
    eps: float,
    mass: float | None = None,
    use_corrected_gradient: bool = True,
) -> torch.Tensor:
    """Compute [S, smoothed S, corrected grad S, density grad] per particle."""
    bsz, n_particles, _, dim = x[:, :, None, :].shape
    mass_value = 1.0 / float(n_particles) if mass is None else float(mass)

    # r_ji = x_j - x_i; rows index i and columns index j.
    r = x[:, None, :, :] - x[:, :, None, :]
    w = _poly6_weight(r, eps)
    wg = _spiky_grad(r, eps)

    rho = mass_value * w.sum(dim=-1).clamp_min(1e-6)
    inv_rho_j = mass_value / rho[:, None, :]

    smooth = (inv_rho_j[..., None] * state[:, None, :, :] * w[..., None]).sum(dim=2)
    density_grad = (mass_value * wg).sum(dim=2)

    diff = state[:, None, :, :] - state[:, :, None, :]
    grad0 = (inv_rho_j[..., None, None] * diff[..., :, None] * wg[..., None, :]).sum(dim=2)

    grad = grad0
    if use_corrected_gradient:
        moment = (inv_rho_j[..., None, None] * r[..., :, None] * wg[..., None, :]).sum(dim=2)
        eye = torch.eye(dim, device=x.device, dtype=x.dtype).view(1, 1, dim, dim)
        det = torch.linalg.det(moment)
        valid = det.abs() > 1e-3
        inv_moment = torch.linalg.inv(moment + (~valid)[..., None, None] * eye)
        grad1 = torch.einsum("bncd,bndk->bnck", grad0, inv_moment)
        corrected = torch.where(valid[:, :, None, None], grad1, grad0)
        grad = grad0 + (corrected - grad0).detach()

    grad = _log_scale(grad)
    density_grad = _log_scale(density_grad)
    return torch.cat(
        [state, smooth, grad.reshape(bsz, n_particles, -1), density_grad],
        dim=-1,
    )


class NPAClassifier(nn.Module):
    """Static-particle NPA with a shared two-layer adaptation MLP."""

    def __init__(self, channels: int = 16, hidden: int = 256, eps: float = 0.1, n_classes: int = 10):
        super().__init__()
        self.channels = channels
        self.eps = eps
        dim = 2
        perception_dim = channels + channels + channels * dim + dim
        self.update = nn.Sequential(
            nn.Linear(perception_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )
        self.readout = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, n_classes),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def initial_state(self, labels_hint: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*labels_hint.shape, self.channels), device=labels_hint.device)

    def rollout(
        self,
        points: torch.Tensor,
        steps: int,
        update_prob: float = 0.5,
        train_mode: bool | None = None,
    ) -> torch.Tensor:
        train_mode = self.training if train_mode is None else train_mode
        state = torch.zeros(points.shape[0], points.shape[1], self.channels, device=points.device)
        # Encode normalized coordinates into the first two hidden channels so
        # the local rule can infer geometry while still communicating locally.
        state[:, :, :2] = points * 2.0 - 1.0
        for _ in range(steps):
            perception = sph_perception(points, state, self.eps)
            delta = self.update(perception)
            if train_mode and update_prob < 1.0:
                mask = (torch.rand(points.shape[:2], device=points.device) < update_prob).to(points.dtype)
                delta = delta * mask[..., None]
            state = state + delta
            state = state.clamp(-8.0, 8.0)
        return state

    def particle_logits(self, points: torch.Tensor, steps: int, update_prob: float = 0.5) -> torch.Tensor:
        state = self.rollout(points, steps=steps, update_prob=update_prob)
        return self.readout(state)

    def forward(self, points: torch.Tensor, steps: int, update_prob: float = 0.5) -> torch.Tensor:
        return self.particle_logits(points, steps=steps, update_prob=update_prob).mean(dim=1)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
