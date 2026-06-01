#!/usr/bin/env python3
"""Simple PointNet-style baseline for PointMNIST."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class PointNetSmall(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.point_mlp(x).max(dim=1).values
        return self.head(h)


def load_npz(path: Path) -> TensorDataset:
    data = np.load(path)
    return TensorDataset(torch.from_numpy(data["points"]).float(), torch.from_numpy(data["labels"]).long())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/pointmnist")
    parser.add_argument("--out-dir", default="checkpoints/pointmnist_pointnet")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = load_npz(Path(args.data_dir) / f"pointmnist_train_{args.n_points}.npz")
    test_ds = load_npz(Path(args.data_dir) / f"pointmnist_test_{args.n_points}.npz")
    if args.train_size:
        train_ds = torch.utils.data.Subset(train_ds, list(range(min(args.train_size, len(train_ds)))))
    if args.test_size:
        test_ds = torch.utils.data.Subset(test_ds, list(range(min(args.test_size, len(test_ds)))))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    model = PointNetSmall().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for _ in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    correct = total = 0
    all_pred = []
    all_logits = []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x.to(device)).cpu()
            pred = logits.argmax(-1)
            all_pred.append(pred.numpy())
            all_logits.append(logits.numpy())
            correct += int((pred == y).sum())
            total += len(y)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "test_accuracy": correct / max(total, 1),
        "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "n_points": args.n_points,
    }
    with (out / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    np.savez_compressed(
        out / "predictions.npz",
        predictions=np.concatenate(all_pred, axis=0).astype(np.int64),
        logits=np.concatenate(all_logits, axis=0).astype(np.float32),
    )
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
