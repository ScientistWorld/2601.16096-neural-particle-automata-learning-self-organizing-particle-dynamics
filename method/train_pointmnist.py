#!/usr/bin/env python3
"""Train and evaluate the NPA PointMNIST classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from npa import NPAClassifier, count_parameters, overflow_loss


def load_npz(path: str | Path) -> TensorDataset:
    data = np.load(path)
    x = torch.from_numpy(data["points"]).float()
    y = torch.from_numpy(data["labels"]).long()
    return TensorDataset(x, y)


def split_train_validation(dataset: Dataset, validation_size: int, seed: int) -> tuple[Dataset, Dataset | None]:
    """Create a deterministic validation split from training data only."""
    if validation_size <= 0:
        return dataset, None
    validation_size = min(validation_size, max(len(dataset) - 1, 0))
    if validation_size == 0:
        return dataset, None
    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    val_indices = indices[:validation_size].tolist()
    train_indices = indices[validation_size:].tolist()
    return torch.utils.data.Subset(dataset, train_indices), torch.utils.data.Subset(dataset, val_indices)


class IndexedTensorDataset(Dataset):
    def __init__(self, base: Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        points, label = self.base[idx]
        return idx, points, label


def evaluate(
    model: NPAClassifier,
    loader: DataLoader,
    steps: int,
    device: torch.device,
    predictions_path: Path | None = None,
) -> tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    mse_sum = 0.0
    all_pred = []
    all_logits = []
    with torch.no_grad():
        for points, labels in loader:
            points = points.to(device)
            labels = labels.to(device)
            logits_per_particle = model.particle_logits(points, steps=steps, update_prob=1.0)
            logits = logits_per_particle.mean(dim=1)
            pred = logits.argmax(dim=-1)
            all_pred.append(pred.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
            correct += int((pred == labels).sum().item())
            total += int(labels.numel())
            target = torch.nn.functional.one_hot(labels, num_classes=10).float()
            mse_sum += float(torch.nn.functional.mse_loss(logits, target, reduction="sum").item())
    if predictions_path is not None:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            predictions_path,
            predictions=np.concatenate(all_pred, axis=0).astype(np.int64),
            logits=np.concatenate(all_logits, axis=0).astype(np.float32),
        )
    return correct / max(total, 1), mse_sum / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/pointmnist")
    parser.add_argument("--out-dir", default="checkpoints/pointmnist_npa")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-min", type=int, default=12)
    parser.add_argument("--steps-max", type=int, default=24)
    parser.add_argument("--eval-steps", type=int, default=24)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--pool-size", type=int, default=1024)
    parser.add_argument("--reset-prob", type=float, default=0.1)
    parser.add_argument("--overflow-weight", type=float, default=1e-3)
    parser.add_argument("--validation-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to continue training from.")
    parser.add_argument("--epoch-offset", type=int, default=0, help="Epoch number offset for resumed runs.")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = load_npz(Path(args.data_dir) / f"pointmnist_train_{args.n_points}.npz")
    test_ds = load_npz(Path(args.data_dir) / f"pointmnist_test_{args.n_points}.npz")
    if args.train_size:
        train_ds = torch.utils.data.Subset(train_ds, list(range(min(args.train_size, len(train_ds)))))
    if args.test_size:
        test_ds = torch.utils.data.Subset(test_ds, list(range(min(args.test_size, len(test_ds)))))
    train_ds, val_ds = split_train_validation(train_ds, args.validation_size, args.seed)

    train_loader = DataLoader(
        IndexedTensorDataset(train_ds),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = NPAClassifier(channels=args.channels, hidden=args.hidden, eps=args.eps).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_metrics: dict | None = None
    pool_size = min(args.pool_size, len(train_ds))
    state_pool = torch.zeros(pool_size, args.n_points, args.channels, dtype=torch.float32)
    pool_owner = torch.full((pool_size,), -1, dtype=torch.long)
    if args.resume:
        try:
            checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        best_metrics = checkpoint.get("metrics")
        print(json.dumps({"resumed_from": args.resume, "previous_best": best_metrics}), flush=True)

    for epoch in range(1, args.epochs + 1):
        reported_epoch = args.epoch_offset + epoch
        model.train()
        for idx, points, labels in train_loader:
            points = points.to(device)
            labels = labels.to(device)
            pool_idx = (idx % pool_size).long()
            init_state = state_pool[pool_idx].to(device)
            same_owner = pool_owner[pool_idx].to(device) == idx.to(device)
            if not bool(same_owner.all().item()):
                init_state = init_state.clone()
                init_state[~same_owner] = 0.0
            if args.reset_prob > 0:
                reset_mask = torch.rand(init_state.shape[0], device=device) < args.reset_prob
                init_state = init_state.clone()
                init_state[reset_mask] = 0.0
            steps = random.randint(args.steps_min, args.steps_max)
            final_state, delta_norm = model.rollout(
                points,
                steps=steps,
                update_prob=0.5,
                initial_state=init_state,
                return_delta_norm=True,
            )
            logits_per_particle = model.readout(final_state)
            target = torch.nn.functional.one_hot(labels, num_classes=10).float()
            consensus_target = target[:, None, :].expand_as(logits_per_particle)
            loss = (
                torch.nn.functional.mse_loss(logits_per_particle, consensus_target)
                + args.overflow_weight * overflow_loss(final_state)
                + 1e-5 * delta_norm
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            state_pool[pool_idx] = final_state.detach().cpu()
            pool_owner[pool_idx] = idx.cpu()
        selection_loader = val_loader if val_loader is not None else test_loader
        selection_acc, selection_mse = evaluate(model, selection_loader, steps=args.eval_steps, device=device)
        row = {
            "epoch": reported_epoch,
            "selection_accuracy": selection_acc,
            "selection_l2_mse": selection_mse,
        }
        if val_loader is not None:
            row["val_accuracy"] = selection_acc
            row["val_l2_mse"] = selection_mse
        history.append(row)
        print(json.dumps(row), flush=True)
        current = {
            "selection_accuracy": selection_acc,
            "selection_l2_mse": selection_mse,
            "parameter_count": count_parameters(model),
            "n_points": args.n_points,
            "eval_steps": args.eval_steps,
            "train_examples": len(train_ds),
            "validation_examples": 0 if val_ds is None else len(val_ds),
            "test_examples": len(test_ds),
            "pool_size": pool_size,
            "reset_prob": args.reset_prob,
            "best_epoch": reported_epoch,
        }
        if val_loader is not None:
            current["val_accuracy"] = selection_acc
            current["val_l2_mse"] = selection_mse
        previous_selection = None if best_metrics is None else best_metrics.get(
            "selection_accuracy", best_metrics.get("val_accuracy", best_metrics.get("test_accuracy", -1.0))
        )
        if best_metrics is None or selection_acc > previous_selection:
            best_metrics = current
            torch.save({"model": model.state_dict(), "args": vars(args), "metrics": current}, out_dir / "model.pt")

    assert best_metrics is not None
    try:
        checkpoint = torch.load(out_dir / "model.pt", map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(out_dir / "model.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_acc, test_mse = evaluate(
        model,
        test_loader,
        steps=args.eval_steps,
        device=device,
        predictions_path=out_dir / "predictions.npz",
    )
    metrics = best_metrics | {
        "final_selection_accuracy": history[-1]["selection_accuracy"],
        "test_accuracy": test_acc,
        "test_l2_mse": test_mse,
        "final_test_accuracy": test_acc,
    }
    torch.save({"model": model.state_dict(), "args": vars(args), "metrics": metrics}, out_dir / "model.pt")
    with (out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
