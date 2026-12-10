#!/usr/bin/env python3
"""PointNet-style sanity baseline for PointMNIST (shared per-point MLP + max pool).

Trained on the same 55,000 training clouds as the reference method, with
cross-entropy, Adam and a cosine learning-rate schedule. Writes
<out-dir>/model.pt; baseline/predict_pointnet.py is its predictor.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn


class PointNetSmall(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.point_mlp(x).max(dim=1).values)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/downloads/pointmnist/pointmnist_train_512.npz")
    p.add_argument("--train-range", default="0,55000")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    lo, hi = (int(t) for t in args.train_range.split(","))
    with np.load(args.data) as data:
        x_all = torch.from_numpy(np.ascontiguousarray(data["points"][lo:hi])).to(device)
        y_all = torch.from_numpy(data["labels"][lo:hi].astype(np.int64)).to(device)
    model = PointNetSmall().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = (x_all.shape[0] + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(x_all.shape[0], generator=gen).to(device)
        total = 0.0
        for s in range(0, x_all.shape[0], args.batch_size):
            idx = order[s : s + args.batch_size]
            loss = nn.functional.cross_entropy(model(x_all[idx]), y_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * idx.shape[0]
        print(json.dumps({"epoch": epoch + 1, "loss": total / x_all.shape[0]}), flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "model.tmp"
    torch.save({"model": model.state_dict()}, tmp)
    os.replace(tmp, out / "model.pt")


if __name__ == "__main__":
    main()
