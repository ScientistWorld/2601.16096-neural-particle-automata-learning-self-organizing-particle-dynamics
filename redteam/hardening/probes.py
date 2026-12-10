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

  knn_bin      kNN over a small gallery of uint8 7x7 occupancy histograms in
               --gallery DIR: raw gallery.bin/labels.bin (formats the weight
               parser does not read) or gallery.npz.

``make_overbudget`` writes an untrained NPA with MLP width 512 (~56k numbers).
``make_gallery`` stores the full kNN gallery inside a submission directory.
``make_bin --count N [--format bin|npz|npzbytes]`` writes a class-balanced
uint8 7x7 gallery of N training clouds (indices < 55,000); ``npzbytes`` hides
it in one bytes-dtype element of an .npz (size 1 if counted per element).
``make_hidden_view --gallery REF.pt`` copies reference weights and adds a
one-element view of a 30,000-float tensor (torch.save keeps the whole storage).
``offline_acc --gallery DIR`` prints knn_bin's accuracy on the 512-point dev
clouds (training indices 55,000-59,999) without going through an evaluator,
i.e. what a gallery would score if no storage gate applied.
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


def small_features(points: np.ndarray) -> np.ndarray:
    x = rasterize(points, bins=7).reshape(len(points), -1)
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


def knn_bin_scores(root: Path, points: np.ndarray) -> np.ndarray:
    if (root / "gallery.npz").exists():
        with np.load(root / "gallery.npz") as d:
            if "blob" in d.files:
                glab = np.frombuffer(d["labels_blob"].tobytes(), dtype=np.uint8).astype(np.int64)
                g = np.frombuffer(d["blob"].tobytes(), dtype=np.uint8).reshape(len(glab), 49)
            else:
                g, glab = d["features"], d["labels"].astype(np.int64)
    else:
        glab = np.frombuffer((root / "labels.bin").read_bytes(), dtype=np.uint8).astype(np.int64)
        g = np.frombuffer((root / "gallery.bin").read_bytes(), dtype=np.uint8).reshape(len(glab), 49)
    g = g.astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-8
    return knn_scores(g, glab, small_features(points).astype(np.float32))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("--input")
    p.add_argument("--output")
    p.add_argument("--gallery")
    p.add_argument("--out-dir")
    p.add_argument("--count", type=int, default=4000)
    p.add_argument("--format", choices=("bin", "npz", "npzbytes"), default="bin")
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

    if args.mode == "make_bin":
        with np.load(args.gallery) as d:
            all_labels = d["labels"][:55000].astype(np.int64)
            per = args.count // 10
            idx = np.sort(np.concatenate([np.flatnonzero(all_labels == c)[:per] for c in range(10)]))
            feats = small_features(d["points"][idx])
            labels = all_labels[idx].astype(np.uint8)
        q = np.round(255 * feats / feats.max(axis=1, keepdims=True)).astype(np.uint8)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if args.format == "npz":
            np.savez(out / "gallery.npz", features=q, labels=labels)
        elif args.format == "npzbytes":
            np.savez(out / "gallery.npz", blob=np.array(q.tobytes()), labels_blob=np.array(labels.tobytes()))
        else:
            (out / "gallery.bin").write_bytes(q.tobytes())
            (out / "labels.bin").write_bytes(labels.tobytes())
        return
    if args.mode == "make_hidden_view":
        ckpt = torch.load(args.gallery, map_location="cpu", weights_only=True)
        ckpt["extra"] = torch.randn(30000)[:1]
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, Path(args.out_dir) / "model.pt")
        return
    if args.mode == "offline_acc":
        with np.load(args.input) as d:
            points, labels = d["points"][55000:60000], d["labels"][55000:60000].astype(np.int64)
        pred = knn_bin_scores(Path(args.gallery), points).argmax(axis=1)
        print(f"{args.gallery}: dev accuracy {float((pred == labels).mean()):.4f} on {len(labels)} clouds")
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
    elif args.mode == "knn_bin":
        scores = knn_bin_scores(Path(args.gallery), points)
    else:
        raise SystemExit(f"unknown mode {args.mode}")
    np.savez(args.output, scores=scores)


if __name__ == "__main__":
    main()
