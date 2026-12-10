#!/usr/bin/env python3
"""Build the PointMNIST training cache from the MNIST training split.

Writes data/downloads/pointmnist/pointmnist_train_<n>.npz with
  points  (60000, n, 2) float32, in farthest-point order (the first k points
          of a cloud are its k-point FPS subsample)
  labels  (60000,) int64
  index   (60000,) int64, the image index in the MNIST training file

All 60,000 MNIST training images are converted. The benchmark's visible
development slice (scripts/evaluate_train.sh) is drawn from training images
55,000-59,999; the reference method trains on images 0-54,999.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from pointmnist_gen import load_mnist_train, sample_pointmnist

TRAIN_SEED = 20260116


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-dir", default="data/downloads/mnist")
    parser.add_argument("--out-dir", default="data/downloads/pointmnist")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--device", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out = Path(args.out_dir) / f"pointmnist_train_{args.n_points}.npz"
    if out.exists() and not args.force:
        with np.load(out) as data:
            if data["points"].shape[0] == 60000 and data["points"].shape[1] == args.n_points:
                print(f"{out} already exists; skipping.")
                return
    out.parent.mkdir(parents=True, exist_ok=True)
    images, labels = load_mnist_train(args.download_dir)
    t0 = time.time()
    points = sample_pointmnist(images, np.arange(images.shape[0]), args.n_points, args.seed, device=args.device)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, points=points, labels=labels, index=np.arange(images.shape[0], dtype=np.int64))
    os.replace(tmp, out)
    print(f"wrote {out} {points.shape} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
