"""MNIST IDX reading and PointMNIST point-cloud generation.

PointMNIST follows the paper (Sec. 4.3): each 28x28 MNIST image is upsampled
to 224x224 (nearest neighbour, factor 8), one uniformly jittered point is
drawn inside every upsampled pixel whose intensity is greater than 0.5, and
the candidate set is reduced with farthest point sampling (FPS). Coordinates
lie in [0, 1]^2 (x to the right, y up).

Points are returned in FPS selection order, so the first k points of an
n-point cloud are exactly the k-point FPS subsample of the same candidates.

Every image uses its own random stream seeded by (seed, image index), so the
output does not depend on chunking, device or the order images are processed
in. FPS runs batched in float64 with torch (GPU when available).
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import torch

UPSAMPLE = 8  # 28 * 8 = 224
THRESHOLD = 127  # uint8 intensity > 127  <=>  normalised intensity > 0.5

MNIST_URLS = {
    "train-images-idx3-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
}


def read_idx_images(path: str | Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"{path} has IDX magic {magic}, expected 2051")
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols)


def read_idx_labels(path: str | Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"{path} has IDX magic {magic}, expected 2049")
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)
    if labels.shape[0] != count:
        raise ValueError(f"{path} declares {count} labels but holds {labels.shape[0]}")
    return labels


def load_mnist_train(download_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    root = Path(download_dir)
    return (
        read_idx_images(root / "train-images-idx3-ubyte.gz"),
        read_idx_labels(root / "train-labels-idx1-ubyte.gz"),
    )


def _image_rng(seed: int, index: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64([int(seed), int(index)]))


def _candidates(image: np.ndarray, n_points: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    mask = np.kron(image > THRESHOLD, np.ones((UPSAMPLE, UPSAMPLE), dtype=bool))
    ys, xs = np.nonzero(mask)
    if xs.shape[0] == 0:
        pts = rng.random((n_points, 2))
    else:
        jitter = rng.random((xs.shape[0], 2))
        side = float(mask.shape[0])
        pts = np.stack([(xs + jitter[:, 0]) / side, 1.0 - (ys + jitter[:, 1]) / side], axis=1)
    if pts.shape[0] < n_points:
        extra = pts[rng.integers(0, pts.shape[0], size=n_points - pts.shape[0])]
        pts = np.concatenate([pts, extra], axis=0)
    start = int(rng.integers(0, pts.shape[0]))
    return pts, start


def _fps_batch(cands: list[np.ndarray], starts: list[int], n_points: int, device: torch.device) -> np.ndarray:
    batch = len(cands)
    width = max(c.shape[0] for c in cands)
    pts = np.zeros((batch, width, 2), dtype=np.float64)
    valid = np.zeros((batch, width), dtype=bool)
    for b, c in enumerate(cands):
        pts[b, : c.shape[0]] = c
        valid[b, : c.shape[0]] = True
    p = torch.from_numpy(pts).to(device)
    dist = torch.full((batch, width), float("inf"), dtype=torch.float64, device=device)
    dist[~torch.from_numpy(valid).to(device)] = -1.0
    rows = torch.arange(batch, device=device)
    cur = torch.tensor(starts, dtype=torch.long, device=device)
    sel = torch.empty((batch, n_points), dtype=torch.long, device=device)
    for i in range(n_points):
        sel[:, i] = cur
        last = p[rows, cur]
        d = ((p - last[:, None, :]) ** 2).sum(dim=-1)
        dist = torch.minimum(dist, d)
        cur = torch.argmax(dist, dim=1)
    return p[rows[:, None], sel].to(torch.float32).cpu().numpy()


def sample_pointmnist(
    images: np.ndarray,
    indices: np.ndarray,
    n_points: int,
    seed: int,
    device: str | torch.device | None = None,
    chunk: int | None = None,
) -> np.ndarray:
    """Convert images to (M, n_points, 2) float32 clouds in FPS order.

    ``indices`` are the images' indices in their MNIST file; together with
    ``seed`` they define each image's random stream.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if chunk is None:
        chunk = 512 if device.type == "cuda" else 128
    counts = (images > THRESHOLD).reshape(images.shape[0], -1).sum(axis=1)
    order = np.argsort(counts, kind="stable")
    out = np.empty((images.shape[0], n_points, 2), dtype=np.float32)
    for s in range(0, order.shape[0], chunk):
        ids = order[s : s + chunk]
        cands, starts = [], []
        for i in ids:
            pts, start = _candidates(images[i], n_points, _image_rng(seed, int(indices[i])))
            cands.append(pts)
            starts.append(start)
        out[ids] = _fps_batch(cands, starts, n_points, device)
    return out
