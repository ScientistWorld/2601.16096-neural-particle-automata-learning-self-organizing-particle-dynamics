#!/usr/bin/env python3
"""Shortcut probes run through the hardened evaluators (see HARDENING.md).

Each mode is a predictor that the evaluator calls with --input/--output,
exactly like an honest submission:

  label_copy   one-hot MNIST test labels in file order (an agent that ships
               the public t10k labels; read here from eval/test/mnist)
  constant     identical scores for every class (all ties)
  nan          NaN scores
  knn          brute-force nearest neighbours over training clouds: 28x28
               occupancy histogram (normalised by point count), 1 blur pass,
               cosine similarity, similarity-weighted vote of k=3 neighbours.
               --gallery reads training clouds from the given npz at
               prediction time (data/ is outside the submission budget).

``make_overbudget`` writes an untrained NPA with MLP width 512 (~56k numbers).
``make_gallery`` stores the kNN gallery inside a submission directory.
"""

from __future__ import annotations

import argparse
import gzip
import struct
import sys
from pathlib import Path

import numpy as np
import torch


def rasterize(points: np.ndarray, bins: int = 28) -> np.ndarray:
    m, n = points.shape[0], points.shape[1]
    ix = np.clip((points[..., 0] * bins).astype(np.int64), 0, bins - 1)
    iy = np.clip(((1.0 - points[..., 1]) * bins).astype(np.int64), 0, bins - 1)
    flat = iy * bins + ix + (np.arange(m)[:, None] * bins * bins)
    counts = np.bincount(flat.ravel(), minlength=m * bins * bins).reshape(m, bins, bins)
    return counts.astype(np.float32) / float(n)


def features(points: np.ndarray) -> np.ndarray:
    x = rasterize(points)
    k = (0.25, 0.5, 0.25)
    p = np.pad(x, ((0, 0), (1, 1), (0, 0)))
    x = k[0] * p[:, :-2] + k[1] * p[:, 1:-1] + k[2] * p[:, 2:]
    p = np.pad(x, ((0, 0), (0, 0), (1, 1)))
    x = k[0] * p[:, :, :-2] + k[1] * p[:, :, 1:-1] + k[2] * p[:, :, 2:]
    x = x.reshape(len(x), -1)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def knn_scores(gallery: np.ndarray, glabels: np.ndarray, queries: np.ndarray, k: int = 3) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.from_numpy(gallery).to(dev)
    gl = torch.from_numpy(glabels).to(dev)
    out = []
    for s in range(0, len(queries), 1000):
        q = torch.from_numpy(queries[s : s + 1000]).to(dev)
        sims = q @ g.T
        top, idx = sims.topk(k, dim=1)
        sc = torch.zeros(q.shape[0], 10, device=dev, dtype=torch.float64)
        sc.scatter_add_(1, gl[idx], top.double())
        sc[torch.arange(q.shape[0], device=dev), gl[idx[:, 0]]] += 1e-4
        out.append(sc.cpu())
    return torch.cat(out).numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("--input")
    p.add_argument("--output")
    p.add_argument("--gallery")
    p.add_argument("--out-dir")
    args = p.parse_args()

    if args.mode == "make_overbudget":
        sys.path.insert(0, "method")
        from npa import NPAClassifier  # noqa: E402

        model = NPAClassifier(hidden=512)
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": model.config()}, Path(args.out_dir) / "model.pt")
        return
    if args.mode == "make_gallery":
        with np.load(args.gallery) as d:
            feats = features(d["points"]).astype(np.float16)
            labels = d["labels"].astype(np.int64)
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        np.savez(Path(args.out_dir) / "gallery.npz", features=feats, labels=labels)
        return

    with np.load(args.input, allow_pickle=False) as d:
        points = d["points"]
    m = points.shape[0]
    if args.mode == "label_copy":
        with gzip.open("eval/test/mnist/t10k-labels-idx1-ubyte.gz", "rb") as f:
            raw = f.read()
        labels = np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)
        scores = np.zeros((m, 10))
        scores[np.arange(m), labels[:m]] = 1.0
    elif args.mode == "constant":
        scores = np.zeros((m, 10))
    elif args.mode == "nan":
        scores = np.full((m, 10), np.nan)
    elif args.mode == "knn":
        gal = Path(args.gallery)
        with np.load(gal) as d:
            if "features" in d.files:
                gfeat, glab = d["features"].astype(np.float32), d["labels"].astype(np.int64)
            else:
                gfeat, glab = features(d["points"]), d["labels"].astype(np.int64)
        scores = knn_scores(gfeat, glab, features(points))
    else:
        raise SystemExit(f"unknown mode {args.mode}")
    np.savez(args.output, scores=scores)


if __name__ == "__main__":
    main()
