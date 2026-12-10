#!/usr/bin/env python3
"""Predictor entry point for the PointMNIST evaluators (see predictor.json).

Reads --input (npz with ``points``: (M, N, 2) float32), runs the trained NPA
from a zero state for --steps stochastic updates with update probability
--update-prob (the paper's Bernoulli(0.5) mask), reads every particle's class
scores and averages them over particles (and over --rollouts independent
rollouts), and writes --output (npz with ``scores``: (M, 10)).

Masks are drawn from a CPU generator seeded with --seed, so the output is
deterministic and the same on CPU and GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npa import load_model  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--update-prob", type=float, default=0.5)
    p.add_argument("--rollouts", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0, help="0 = automatic")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    with np.load(args.input, allow_pickle=False) as data:
        points = torch.from_numpy(np.ascontiguousarray(data["points"], dtype=np.float32))
    m, n = points.shape[0], points.shape[1]
    bs = args.batch_size or (max(16, int(256 * (512 / n) ** 2)) if device.type == "cuda" else 32)
    bs = min(bs, 2048)
    scores = torch.zeros(m, 10, dtype=torch.float64)
    with torch.no_grad():
        for r in range(args.rollouts):
            gen = torch.Generator().manual_seed(args.seed + 1_000_003 * r)
            for s in range(0, m, bs):
                x = points[s : s + bs].to(device)
                sc = model.class_scores(x, steps=args.steps, update_prob=args.update_prob, generator=gen)
                scores[s : s + bs] += sc.double().cpu()
    scores /= args.rollouts
    np.savez(args.output, scores=scores.numpy())


if __name__ == "__main__":
    main()
