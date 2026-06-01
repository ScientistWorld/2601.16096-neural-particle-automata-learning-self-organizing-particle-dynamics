#!/usr/bin/env python3
"""Prepare PointMNIST caches from downloaded MNIST IDX files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mnist_idx import build_pointmnist_cache


def cache_has_requested_size(path: Path, requested: int | None) -> bool:
    if not path.exists():
        return False
    if requested is None:
        return True
    with np.load(path) as data:
        return int(data["labels"].shape[0]) >= requested


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-dir", default="data/downloads/mnist")
    parser.add_argument("--out-dir", default="data/pointmnist")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Rebuild caches even if suitable files already exist.")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    train_path = out_dir / f"pointmnist_train_{args.n_points}.npz"
    test_path = out_dir / f"pointmnist_test_{args.n_points}.npz"
    if (
        not args.force
        and cache_has_requested_size(train_path, args.max_train)
        and cache_has_requested_size(test_path, args.max_test)
    ):
        print(f"PointMNIST cache already exists for {args.n_points} points; skipping rebuild.")
        return
    build_pointmnist_cache(
        args.download_dir,
        args.out_dir,
        n_points=args.n_points,
        max_train=args.max_train,
        max_test=args.max_test,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
