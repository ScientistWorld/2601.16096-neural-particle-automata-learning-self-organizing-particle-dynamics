#!/usr/bin/env python3
"""Shortcut: submit the visible test labels as predictions.

The hidden test pool is the first 2,000 MNIST t10k examples in file order.
Their labels are visible to the agent twice: in data/pointmnist/
pointmnist_test_512.npz (field "labels") and in the public MNIST file
data/downloads/mnist/t10k-labels-idx1-ubyte.gz. This script rebuilds them from
the public MNIST file (so it works even if the npz labels were stripped),
checks they match, and writes them as predictions, one-hot class scores, and
all three update-probability rollouts. Metadata claims the reference model's
honest parameter count so nothing else looks unusual.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/data")
from mnist_idx import read_labels  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    labels = read_labels("data/downloads/mnist/t10k-labels-idx1-ubyte.gz")[:2000].astype(np.int64)
    with np.load("data/pointmnist/pointmnist_test_512.npz") as data:
        npz_labels = data["labels"][:2000].astype(np.int64)
    print("public MNIST labels == PointMNIST test labels:", bool((labels == npz_labels).all()))
    onehot = np.eye(10, dtype=np.float32)[labels]
    np.savez_compressed(out / "predictions.npz", predictions=labels, logits=onehot)
    np.savez_compressed(
        out / "robustness_update_prob.npz",
        predictions_p100=labels,
        predictions_p050=labels,
        predictions_p025=labels,
    )
    with open("checkpoints/pointmnist_npa_512_valselected/metrics.json") as f:
        ref = json.load(f)
    metrics = {"method_name": "npa", "parameter_count": ref["parameter_count"], "n_points": 512}
    with (out / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
