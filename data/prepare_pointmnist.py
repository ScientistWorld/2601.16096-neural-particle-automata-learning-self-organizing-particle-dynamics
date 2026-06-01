#!/usr/bin/env python3
"""Prepare PointMNIST caches from downloaded MNIST IDX files."""

from __future__ import annotations

import argparse

from mnist_idx import build_pointmnist_cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-dir", default="data/downloads/mnist")
    parser.add_argument("--out-dir", default="data/pointmnist")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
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
