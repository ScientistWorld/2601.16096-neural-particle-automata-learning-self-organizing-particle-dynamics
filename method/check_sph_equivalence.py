#!/usr/bin/env python3
"""Check that the matrix form of SPH perception equals the pairwise form.

Compares ``sph_perception`` (precomputed geometry + matrix products) with
``sph_perception_dense`` (direct pairwise sums, the earlier implementation)
on PointMNIST clouds with random states, for the forward values and for the
gradient with respect to the states. Exits non-zero on a mismatch.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from npa import sph_geometry, sph_perception, sph_perception_dense


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/downloads/pointmnist/pointmnist_train_512.npz")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    with np.load(args.data) as data:
        pts = torch.from_numpy(data["points"][:4]).double().to(device)
    worst = 0.0
    for n in (512, 256, 128):
        x = pts[:, :n]
        torch.manual_seed(n)
        s = (torch.randn(x.shape[0], n, 16, dtype=torch.float64, device=device) * 0.5).requires_grad_(True)
        a = sph_perception(s, sph_geometry(x, 0.1))
        b = sph_perception_dense(x, s, 0.1)
        w = torch.randn_like(a)
        ga = torch.autograd.grad((a * w).sum(), s)[0]
        gb = torch.autograd.grad((b * w).sum(), s)[0]
        fwd = float((a - b).abs().max() / (b.abs().max() + 1e-12))
        bwd = float((ga - gb).abs().max() / (gb.abs().max() + 1e-12))
        worst = max(worst, fwd, bwd)
        print(f"n={n}: forward rel err {fwd:.2e}, backward rel err {bwd:.2e}", flush=True)
    if worst > 1e-9:
        print("MISMATCH", flush=True)
        sys.exit(1)
    print("sph_perception matches the pairwise formulation", flush=True)


if __name__ == "__main__":
    main()
