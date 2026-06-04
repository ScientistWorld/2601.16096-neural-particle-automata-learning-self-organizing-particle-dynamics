#!/usr/bin/env python3
"""Generate prediction artifacts from a trained PointMNIST NPA checkpoint."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npa import NPAClassifier, count_parameters  # noqa: E402


def load_npz(path: str | Path, limit: int | None) -> TensorDataset:
    data = np.load(path)
    points = data["points"]
    labels = data["labels"]
    if limit is not None:
        points = points[:limit]
        labels = labels[:limit]
    return TensorDataset(torch.from_numpy(points).float(), torch.from_numpy(labels).long())


def predict(
    model: NPAClassifier,
    loader: DataLoader,
    device: torch.device,
    steps: int,
    update_prob: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model.eval()
    all_predictions = []
    all_logits = []
    consensus_values = []
    with torch.no_grad():
        for points, _labels in loader:
            points = points.to(device)
            per_particle_logits = model.particle_logits(points, steps=steps, update_prob=update_prob)
            logits = per_particle_logits.mean(dim=1)
            predictions = logits.argmax(dim=-1)
            particle_predictions = per_particle_logits.argmax(dim=-1)
            consensus = (particle_predictions == predictions[:, None]).float().mean(dim=1)
            all_predictions.append(predictions.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
            consensus_values.append(consensus.cpu().numpy())
    return (
        np.concatenate(all_predictions).astype(np.int64),
        np.concatenate(all_logits).astype(np.float32),
        float(np.concatenate(consensus_values).mean()),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data/pointmnist")
    parser.add_argument("--out-dir", default="checkpoints/pointmnist_npa_512_valselected")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--update-probs", default="1.0,0.5,0.25")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location=device)
    model_args = checkpoint.get("args", {})
    model = NPAClassifier(
        channels=int(model_args.get("channels", 16)),
        hidden=int(model_args.get("hidden", 256)),
        eps=float(model_args.get("eps", 0.1)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])

    dataset = load_npz(Path(args.data_dir) / f"pointmnist_test_{args.n_points}.npz", args.test_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    update_probs = [float(p.strip()) for p in args.update_probs.split(",") if p.strip()]
    arrays: dict[str, np.ndarray] = {}
    metrics: dict[str, float] = {
        "parameter_count": float(count_parameters(model)),
        "n_points": float(args.n_points),
        "eval_steps": float(args.steps),
    }
    labels = np.array([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)
    reference_predictions = None

    for update_prob in update_probs:
        tag = f"p{int(round(update_prob * 100)):03d}"
        predictions, logits, consensus = predict(
            model,
            loader,
            device=device,
            steps=args.steps,
            update_prob=update_prob,
            seed=args.seed + int(round(update_prob * 1000)),
        )
        arrays[f"predictions_{tag}"] = predictions
        arrays[f"logits_{tag}"] = logits
        metrics[f"accuracy_{tag}"] = float((predictions == labels).mean())
        metrics[f"consensus_{tag}"] = consensus
        if update_prob == 1.0:
            reference_predictions = predictions
            np.savez_compressed(out_dir / "predictions.npz", predictions=predictions, logits=logits)

    if reference_predictions is not None:
        agreements = []
        for key, predictions in arrays.items():
            if key.startswith("predictions_p") and key != "predictions_p100":
                agreements.append(predictions == reference_predictions)
        if agreements:
            metrics["update_prob_stability"] = float(np.stack(agreements, axis=0).all(axis=0).mean())

    np.savez_compressed(out_dir / "robustness_update_prob.npz", **arrays)
    with (out_dir / "robustness_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
