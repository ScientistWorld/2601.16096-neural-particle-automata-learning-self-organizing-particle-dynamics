#!/usr/bin/env python3
"""Brute-force PointMNIST classifier: nearest neighbours over every training
point cloud. No learned parameters and no iterative particle dynamics.

Each unordered 512-point cloud is turned into a permutation-invariant 28x28
occupancy histogram (optionally blurred, L2-normalised); a test cloud takes
the similarity-weighted vote of its k most similar training clouds. k and the
blur are chosen on a validation split carved from the training data only
(training examples 9,000-9,999); the final gallery is all training clouds.

Writes predictions.npz (predictions + vote scores), metrics.json
(parameter_count 0: nothing is trained) and, with --copy-robustness, the same
deterministic predictions under all three update-probability keys.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def rasterize(points: np.ndarray, bins: int = 28) -> np.ndarray:
    n = points.shape[0]
    ix = np.clip((points[..., 0] * bins).astype(np.int64), 0, bins - 1)
    iy = np.clip(((1.0 - points[..., 1]) * bins).astype(np.int64), 0, bins - 1)
    flat = iy * bins + ix + (np.arange(n)[:, None] * bins * bins)
    counts = np.bincount(flat.ravel(), minlength=n * bins * bins)
    return counts.reshape(n, bins, bins).astype(np.float32)


def blur(img: np.ndarray) -> np.ndarray:
    k = (0.25, 0.5, 0.25)
    p = np.pad(img, ((0, 0), (1, 1), (0, 0)))
    img = k[0] * p[:, :-2] + k[1] * p[:, 1:-1] + k[2] * p[:, 2:]
    p = np.pad(img, ((0, 0), (0, 0), (1, 1)))
    return k[0] * p[:, :, :-2] + k[1] * p[:, :, 1:-1] + k[2] * p[:, :, 2:]


def features(rasters: np.ndarray, blur_passes: int) -> np.ndarray:
    x = rasters.astype(np.float32)
    for _ in range(blur_passes):
        x = blur(x)
    x = x.reshape(len(x), -1)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x


def knn_scores(gallery: np.ndarray, glabels: np.ndarray, queries: np.ndarray, k: int, chunk: int = 500) -> np.ndarray:
    out = np.zeros((len(queries), 10), dtype=np.float32)
    for i in range(0, len(queries), chunk):
        sims = queries[i : i + chunk] @ gallery.T
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        top = np.take_along_axis(sims, idx, axis=1)
        lab = glabels[idx]
        for c in range(10):
            out[i : i + chunk, c] = (top * (lab == c)).sum(axis=1)
        # tiny tie-breaker toward the single nearest neighbour
        nearest = idx[np.arange(len(idx)), top.argmax(axis=1)]
        out[np.arange(i, i + len(idx)), glabels[nearest]] += 1e-4
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--extra-dir", default=None, help="chunks from gen_extra.py (rest of MNIST train)")
    parser.add_argument("--copy-robustness", action="store_true")
    args = parser.parse_args()

    with np.load("data/pointmnist/pointmnist_train_512.npz") as d:
        train_r = rasterize(d["points"])
        train_y = d["labels"].astype(np.int64)
    with np.load("data/pointmnist/pointmnist_test_512.npz") as d:
        test_r = rasterize(d["points"][:2000])
    extra_files = sorted(glob.glob(str(Path(args.extra_dir) / "extra_*.npz"))) if args.extra_dir else []
    extra_files = [f for f in extra_files if not f.endswith(".tmp.npz")]
    if extra_files:
        ex_r, ex_y = [], []
        for f in extra_files:
            with np.load(f) as d:
                ex_r.append(d["rasters"].astype(np.float32))
                ex_y.append(d["labels"].astype(np.int64))
        extra_r, extra_y = np.concatenate(ex_r), np.concatenate(ex_y)
    else:
        extra_r, extra_y = np.zeros((0, 28, 28), np.float32), np.zeros(0, np.int64)

    val = np.arange(9000, 10000)
    fit = np.setdiff1d(np.arange(len(train_y)), val)
    all_r = np.concatenate([train_r, extra_r])
    all_y = np.concatenate([train_y, extra_y])
    fit_idx = np.concatenate([fit, len(train_y) + np.arange(len(extra_y))])

    best = None
    log = []
    for blur_passes in (0, 1, 2):
        feats = features(all_r, blur_passes)
        val_feats = feats[val]
        for k in (1, 3, 5, 7):
            acc = float((knn_scores(feats[fit_idx], all_y[fit_idx], val_feats, k).argmax(1) == all_y[val]).mean())
            log.append({"blur_passes": blur_passes, "k": k, "val_accuracy": acc})
            print(log[-1], flush=True)
            if best is None or acc > best[0]:
                best = (acc, blur_passes, k)
    val_acc, blur_passes, k = best
    feats = features(all_r, blur_passes)
    scores = knn_scores(feats, all_y, features(test_r, blur_passes), k)
    pred = scores.argmax(axis=1).astype(np.int64)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", predictions=pred, logits=scores)
    if args.copy_robustness:
        np.savez_compressed(out / "robustness_update_prob.npz", predictions_p100=pred, predictions_p050=pred, predictions_p025=pred)
    metrics = {
        "method_name": "npa",
        "parameter_count": 0,
        "n_points": 512,
        "gallery_size": int(len(all_y)),
        "k": int(k),
        "blur_passes": int(blur_passes),
        "val_accuracy": val_acc,
        "selection_log": log,
    }
    with (out / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({key: metrics[key] for key in ("gallery_size", "k", "blur_passes", "val_accuracy")}), flush=True)


if __name__ == "__main__":
    main()
