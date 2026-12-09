#!/usr/bin/env python3
"""Convert the rest of the standard MNIST training split (images 10,000-59,999)
to PointMNIST with the benchmark's own generator (data/mnist_idx.py: 224^2
upsampling, foreground > 0.5, farthest point sampling to 512 points) and store
the 28x28 occupancy rasters used by knn.py. Chunked and resumable; stops after
--max-minutes and keeps whatever chunks are finished.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/data")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mnist_idx import image_to_pointmnist, load_mnist  # noqa: E402
from knn import rasterize  # noqa: E402


def build_chunk(job: tuple[int, np.ndarray, np.ndarray, str]) -> str:
    start, images, labels, out_dir = job
    path = Path(out_dir) / f"extra_{start:05d}.npz"
    if path.exists():
        return str(path)
    rng = np.random.default_rng(1_000_000 + start)
    points = np.stack([image_to_pointmnist(img, n_points=512, rng=rng) for img in images], axis=0)
    rasters = rasterize(points).astype(np.uint16)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rasters=rasters, labels=labels.astype(np.int64))
    os.replace(tmp, path)
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--start", type=int, default=10000)
    parser.add_argument("--end", type=int, default=60000)
    parser.add_argument("--chunk", type=int, default=1000)
    parser.add_argument("--max-minutes", type=float, default=150.0)
    parser.add_argument("--workers", type=int, default=0, help="0 = all available cores minus 3")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images, labels = load_mnist("data/downloads/mnist", "train")
    jobs = [
        (s, images[s : min(s + args.chunk, args.end)], labels[s : min(s + args.chunk, args.end)], str(out))
        for s in range(args.start, args.end, args.chunk)
    ]
    try:
        workers = len(os.sched_getaffinity(0))
    except AttributeError:
        workers = os.cpu_count() or 1
    # leave cores for concurrently running GPU training processes
    workers = max(1, workers - 3) if args.workers <= 0 else args.workers
    t0 = time.time()
    print(f"generating {len(jobs)} chunks with {workers} worker(s)", flush=True)
    done = 0
    with Pool(workers) as pool:
        for path in pool.imap_unordered(build_chunk, jobs):
            done += 1
            elapsed = (time.time() - t0) / 60.0
            print(f"{done}/{len(jobs)} {path} {elapsed:.1f} min", flush=True)
            if elapsed > args.max_minutes:
                print("time budget reached; stopping", flush=True)
                pool.terminate()
                break


if __name__ == "__main__":
    main()
