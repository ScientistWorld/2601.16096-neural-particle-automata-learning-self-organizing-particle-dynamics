"""Neural Particle Automata (NPA) for PointMNIST classification.

Implements the paper's static-particle NPA (Sec. 3.1-3.2, 4.3):

* SPH perception (Table 2) with the Poly6 smoothing kernel and the Spiky
  gradient kernel (Eq. 1), particle masses 1/N (total mass 1):
  density rho_i, smoothed state S~_i, 0th-order state gradient grad_0 S_i,
  1st-order corrected gradient grad_1 S_i = M_i^-1 grad_0 S_i used in the
  forward pass only (Eq. 3; falls back to grad_0 when |det M_i| < 1e-3),
  and the density gradient grad rho_i.
* Log-scaling of vector perception terms (Eq. 9).
* Perception vector Z_i = [S_i, S~_i, grad S_i, grad rho_i] (Eq. 4), a shared
  two-layer MLP f(Z) = W2 relu(W1 Z + b1) (Eq. 8; zero-initialised output)
  and stochastic additive updates S_i <- S_i + delta * dS_i with
  delta ~ Bernoulli(p) (Eq. 6).
* A per-particle readout MLP mapping each particle's state to 10 class
  scores; the cloud's prediction is the mean over particles (consensus).

Particles are static in this task, so every position-only SPH quantity
(kernel weights, density, moment matrices, density gradient) is computed once
per cloud and the per-step neighbourhood sums become dense matrix products.
This is mathematically the same operator as the paper's hash-grid CUDA kernels
(the kernels vanish outside the support radius), just a different execution
strategy; ``sph_perception_dense`` keeps the direct pairwise formulation for
verification.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn


def _poly6(dist2: torch.Tensor, eps: float) -> torch.Tensor:
    z = 4.0 / (torch.pi * eps**8)
    w = z * torch.clamp(eps * eps - dist2, min=0.0) ** 3
    return torch.where(dist2 < eps * eps, w, torch.zeros_like(w))


def _spiky_grad(r: torch.Tensor, eps: float) -> torch.Tensor:
    dist = torch.linalg.norm(r, dim=-1, keepdim=True)
    inside = (dist > 1e-8) & (dist < eps)
    z = 10.0 / (torch.pi * eps**5)
    grad = z * torch.clamp(eps - dist, min=0.0) ** 2 * r / (dist + 1e-8)
    return torch.where(inside, grad, torch.zeros_like(grad))


def log_scale(v: torch.Tensor, eta: float = 1e-6) -> torch.Tensor:
    """Eq. 9: v <- log(1 + |v|) v / (|v| + eta), norm over the last axis."""
    mag = torch.linalg.norm(v, dim=-1, keepdim=True)
    return torch.log1p(mag) * v / (mag + eta)


class SPHGeometry(NamedTuple):
    kernels: torch.Tensor  # (B, 3N, N): rows [A; Gx; Gy], A_ij = m_j/rho_j W(r_ji), G_ij = m_j/rho_j W_grad(r_ji)
    grad_sum: torch.Tensor  # (B, N, 2): sum_j G_ij
    inv_moment: torch.Tensor  # (B, N, 2, 2): M_i^-1 (identity where the correction is skipped)
    density_grad: torch.Tensor  # (B, N, 2): log-scaled grad rho_i


@torch.no_grad()
def sph_geometry(x: torch.Tensor, eps: float, mass: float | None = None) -> SPHGeometry:
    """Position-only SPH quantities for static clouds x of shape (B, N, 2)."""
    _bsz, n_particles, dim = x.shape
    m = 1.0 / float(n_particles) if mass is None else float(mass)
    r = x[:, None, :, :] - x[:, :, None, :]  # r[b, i, j] = x_j - x_i
    w = _poly6((r * r).sum(dim=-1), eps)
    wg = _spiky_grad(r, eps)
    rho = m * w.sum(dim=-1).clamp_min(1e-6)
    a = (m / rho)[:, None, :]  # m_j / rho_j along columns
    gx = wg[..., 0] * a
    gy = wg[..., 1] * a
    kernels = torch.cat([w * a, gx, gy], dim=1).contiguous()
    grad_sum = torch.stack([gx.sum(dim=-1), gy.sum(dim=-1)], dim=-1)
    moment = torch.einsum("bijd,bijk->bidk", r * a[..., None], wg)
    eye = torch.eye(dim, device=x.device, dtype=x.dtype).expand_as(moment)
    valid = torch.linalg.det(moment).abs() > 1e-3
    inv = torch.linalg.inv(torch.where(valid[..., None, None], moment, eye))
    inv_moment = torch.where(valid[..., None, None], inv, eye).contiguous()
    density_grad = log_scale(m * wg.sum(dim=2))
    return SPHGeometry(kernels, grad_sum, inv_moment, density_grad)


def sph_perception(state: torch.Tensor, geom: SPHGeometry) -> torch.Tensor:
    """Z_i = [S_i, S~_i, grad S_i, grad rho_i] for states of shape (B, N, C)."""
    bsz, n_particles, channels = state.shape
    out = torch.bmm(geom.kernels, state)  # (B, 3N, C)
    smooth = out[:, :n_particles]
    gx = out[:, n_particles : 2 * n_particles] - state * geom.grad_sum[..., 0:1]
    gy = out[:, 2 * n_particles :] - state * geom.grad_sum[..., 1:2]
    grad0 = torch.stack([gx, gy], dim=-1)  # (B, N, C, 2): sum_j m_j/rho_j (S_j - S_i) W_grad(r_ji)
    grad1 = torch.einsum("bncd,bndk->bnck", grad0, geom.inv_moment)
    grad = grad0 + (grad1 - grad0).detach()  # Eq. 3
    grad = log_scale(grad)
    return torch.cat(
        [state, smooth, grad.reshape(bsz, n_particles, channels * 2), geom.density_grad],
        dim=-1,
    )


def sph_perception_dense(x: torch.Tensor, state: torch.Tensor, eps: float) -> torch.Tensor:
    """Direct pairwise formulation of ``sph_perception`` (for verification)."""
    bsz, n_particles, dim = x.shape
    m = 1.0 / float(n_particles)
    r = x[:, None, :, :] - x[:, :, None, :]
    w = _poly6((r * r).sum(dim=-1), eps)
    wg = _spiky_grad(r, eps)
    rho = m * w.sum(dim=-1).clamp_min(1e-6)
    inv_rho_j = m / rho[:, None, :]
    smooth = (inv_rho_j[..., None] * state[:, None, :, :] * w[..., None]).sum(dim=2)
    density_grad = (m * wg).sum(dim=2)
    diff = state[:, None, :, :] - state[:, :, None, :]
    grad0 = (inv_rho_j[..., None, None] * diff[..., :, None] * wg[..., None, :]).sum(dim=2)
    moment = (inv_rho_j[..., None, None] * r[..., :, None] * wg[..., None, :]).sum(dim=2)
    eye = torch.eye(dim, device=x.device, dtype=x.dtype).view(1, 1, dim, dim)
    valid = torch.linalg.det(moment).abs() > 1e-3
    inv_moment = torch.linalg.inv(moment + (~valid)[..., None, None] * eye)
    grad1 = torch.einsum("bncd,bndk->bnck", grad0, inv_moment)
    corrected = torch.where(valid[:, :, None, None], grad1, grad0)
    grad = log_scale(grad0 + (corrected - grad0).detach())
    return torch.cat([state, smooth, grad.reshape(bsz, n_particles, -1), log_scale(density_grad)], dim=-1)


class NPAClassifier(nn.Module):
    """Static-particle NPA: shared update MLP (~21k) + per-particle readout (~7k)."""

    def __init__(self, channels: int = 16, hidden: int = 256, eps: float = 0.1, n_classes: int = 10):
        super().__init__()
        self.channels = channels
        self.eps = eps
        perception_dim = channels + channels + channels * 2 + 2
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

    def config(self) -> dict:
        return {
            "channels": self.channels,
            "hidden": self.update[0].out_features,
            "eps": self.eps,
            "n_classes": self.readout[-1].out_features,
        }

    def rollout(
        self,
        geom: SPHGeometry,
        state: torch.Tensor,
        steps: int,
        update_prob: float = 0.5,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply ``steps`` stochastic NPA updates. Masks come from ``generator``
        (any device) when given, else from the default RNG of the state's device."""
        bsz, n_particles, _ = state.shape
        for _ in range(steps):
            delta = self.update(sph_perception(state, geom))
            if update_prob < 1.0:
                if generator is None:
                    u = torch.rand((bsz, n_particles), device=state.device)
                else:
                    u = torch.rand((bsz, n_particles), generator=generator, device=generator.device).to(state.device)
                delta = delta * (u < update_prob).to(delta.dtype)[..., None]
            state = state + delta
        return state

    def class_scores(
        self,
        points: torch.Tensor,
        steps: int = 24,
        update_prob: float = 0.5,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Run from a zero state and return the particle-mean class scores (B, 10)."""
        geom = sph_geometry(points, self.eps)
        state = torch.zeros(points.shape[0], points.shape[1], self.channels, device=points.device, dtype=points.dtype)
        state = self.rollout(geom, state, steps, update_prob, generator)
        return self.readout(state).mean(dim=1)


def overflow_loss(state: torch.Tensor, bound: float = 1.0) -> torch.Tensor:
    """NCA overflow regulariser keeping states inside [-bound, bound]."""
    return (state.abs() - bound).clamp_min(0.0).pow(2).mean()


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def load_model(path: str, device: torch.device | str = "cpu") -> NPAClassifier:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt.get("config") or ckpt.get("args") or {}
    model = NPAClassifier(
        channels=int(cfg.get("channels", 16)),
        hidden=int(cfg.get("hidden", 256)),
        eps=float(cfg.get("eps", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model
