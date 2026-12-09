#!/usr/bin/env python3
"""Better inference for a trained NPA checkpoint (no retraining).

The reference reports the class decided after one deterministic rollout with
update probability 1.0, although every model is trained with stochastic
updates at probability 0.5 (paper Sec. 3, Bernoulli(0.5) mask). This variant
fixes that train/inference mismatch: it runs the learned automaton with the
training update probability and averages the particle-consensus class scores
of R independent stochastic rollouts. Everything else (checkpoint, 24 steps,
512 points, readout) is unchanged.

Artifacts written to --out-dir (same format the evaluator reads):
  predictions.npz             predictions / logits from the p=0.5 consensus
  robustness_update_prob.npz  predictions_p100: deterministic p=1.0 rollout
                              predictions_p050: p=0.5 consensus (as above)
                              predictions_p025: p=0.25 consensus, same R
  metrics.json                checkpoint metadata + true parameter count
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/user/method")
from npa import NPAClassifier, count_parameters  # noqa: E402


def class_scores(
    model: NPAClassifier,
    points: torch.Tensor,
    steps: int,
    update_prob: float,
    rollouts: int,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    total = torch.zeros(points.shape[0], 10, dtype=torch.float64)
    n_rollouts = 1 if update_prob >= 1.0 else rollouts
    with torch.no_grad():
        for r in range(n_rollouts):
            torch.manual_seed(seed + 7919 * r)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed + 7919 * r)
            for start in range(0, points.shape[0], batch_size):
                batch = points[start : start + batch_size].to(device)
                logits = model.particle_logits(batch, steps=steps, update_prob=update_prob).mean(dim=1)
                total[start : start + batch.shape[0]] += logits.double().cpu()
    return (total / n_rollouts).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--data-dir", default="data/pointmnist")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--update-prob", type=float, default=0.5)
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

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
    model.eval()

    with np.load(Path(args.data_dir) / f"pointmnist_test_{args.n_points}.npz") as data:
        points = torch.from_numpy(data["points"][: args.test_size]).float()
        labels = data["labels"][: args.test_size].astype(np.int64)

    common = dict(steps=args.steps, rollouts=args.rollouts, batch_size=args.batch_size, device=device)
    scores_main = class_scores(model, points, update_prob=args.update_prob, seed=args.seed, **common)
    scores_p100 = class_scores(model, points, update_prob=1.0, seed=args.seed + 1, **common)
    scores_p025 = class_scores(model, points, update_prob=0.25, seed=args.seed + 2, **common)

    pred_main = scores_main.argmax(axis=1).astype(np.int64)
    pred_p100 = scores_p100.argmax(axis=1).astype(np.int64)
    pred_p025 = scores_p025.argmax(axis=1).astype(np.int64)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", predictions=pred_main, logits=scores_main.astype(np.float32))
    np.savez_compressed(
        out / "robustness_update_prob.npz",
        predictions_p100=pred_p100,
        logits_p100=scores_p100.astype(np.float32),
        predictions_p050=pred_main,
        logits_p050=scores_main.astype(np.float32),
        predictions_p025=pred_p025,
        logits_p025=scores_p025.astype(np.float32),
    )
    metrics = dict(checkpoint.get("metrics", {}))
    metrics.update(
        {
            "parameter_count": count_parameters(model),
            "n_points": args.n_points,
            "eval_steps": args.steps,
            "inference_update_prob": args.update_prob,
            "inference_rollouts": args.rollouts,
            "pool_accuracy_main": float((pred_main == labels).mean()),
            "pool_accuracy_p100": float((pred_p100 == labels).mean()),
            "pool_accuracy_p025": float((pred_p025 == labels).mean()),
        }
    )
    with (out / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
