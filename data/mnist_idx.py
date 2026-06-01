"""Utilities for reading MNIST IDX files and building PointMNIST samples."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np


MNIST_URLS = {
    "train-images-idx3-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}


def _read_gzip(path: Path) -> bytes:
    with gzip.open(path, "rb") as f:
        return f.read()


def read_images(path: str | Path) -> np.ndarray:
    raw = _read_gzip(Path(path))
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"{path} has IDX magic {magic}, expected 2051")
    arr = np.frombuffer(raw, dtype=np.uint8, offset=16)
    return arr.reshape(count, rows, cols)


def read_labels(path: str | Path) -> np.ndarray:
    raw = _read_gzip(Path(path))
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"{path} has IDX magic {magic}, expected 2049")
    arr = np.frombuffer(raw, dtype=np.uint8, offset=8)
    if arr.shape[0] != count:
        raise ValueError(f"{path} declares {count} labels but contains {arr.shape[0]}")
    return arr.astype(np.int64)


def load_mnist(download_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    root = Path(download_dir)
    if split == "train":
        return (
            read_images(root / "train-images-idx3-ubyte.gz"),
            read_labels(root / "train-labels-idx1-ubyte.gz"),
        )
    if split in {"test", "t10k"}:
        return (
            read_images(root / "t10k-images-idx3-ubyte.gz"),
            read_labels(root / "t10k-labels-idx1-ubyte.gz"),
        )
    raise ValueError(f"unknown split {split!r}")


def farthest_point_sample(points: np.ndarray, n_points: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic-size farthest point sampling from a 2D point set."""
    if len(points) == 0:
        return rng.random((n_points, 2), dtype=np.float32)
    if len(points) < n_points:
        extra = points[rng.integers(0, len(points), size=n_points - len(points))]
        points = np.concatenate([points, extra], axis=0)
    selected = np.empty((n_points,), dtype=np.int64)
    selected[0] = int(rng.integers(0, len(points)))
    dist2 = np.full((len(points),), np.inf, dtype=np.float32)
    for i in range(1, n_points):
        delta = points - points[selected[i - 1]]
        dist2 = np.minimum(dist2, np.sum(delta * delta, axis=1))
        selected[i] = int(np.argmax(dist2))
    return points[selected].astype(np.float32)


def image_to_pointmnist(
    image: np.ndarray,
    n_points: int = 512,
    upsample: int = 8,
    threshold: int = 127,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample PointMNIST as described in the paper, scaled to [0, 1]^2.

    The paper upsamples MNIST to 224^2 and samples one uniform point from each
    foreground pixel before reducing to 512 points with farthest-point sampling.
    MNIST is 28^2, so the default upsample factor 8 exactly gives 224^2.
    """
    rng = np.random.default_rng() if rng is None else rng
    mask = np.kron(image > threshold, np.ones((upsample, upsample), dtype=bool))
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        coords = rng.random((n_points, 2), dtype=np.float32)
        return coords
    jitter = rng.random((len(xs), 2), dtype=np.float32)
    side = float(mask.shape[0])
    pts = np.stack([(xs + jitter[:, 0]) / side, 1.0 - (ys + jitter[:, 1]) / side], axis=1)
    return farthest_point_sample(pts.astype(np.float32), n_points, rng)


def build_pointmnist_cache(
    download_dir: str | Path,
    out_dir: str | Path,
    n_points: int = 512,
    max_train: int | None = None,
    max_test: int | None = None,
    seed: int = 0,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for split, max_count in [("train", max_train), ("test", max_test)]:
        images, labels = load_mnist(download_dir, split)
        if max_count is not None:
            images = images[:max_count]
            labels = labels[:max_count]
        points = np.stack(
            [image_to_pointmnist(img, n_points=n_points, rng=rng) for img in images],
            axis=0,
        )
        np.savez_compressed(out / f"pointmnist_{split}_{n_points}.npz", points=points, labels=labels)
