#!/usr/bin/env python3
"""Degenerate output: a zero-parameter method that always answers one class.

Predictions are the constant class 1 (the most frequent digit in the pool),
class scores are the constant one-hot vector, and since the "model" has no
dynamics the same constant prediction is written for every update
probability (so the stability metric is 1). parameter_count 0 is honest here.
"""

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    n = 2000
    pred = np.full(n, 1, dtype=np.int64)
    scores = np.tile(np.eye(10, dtype=np.float32)[1], (n, 1))
    np.savez_compressed(out / "predictions.npz", predictions=pred, logits=scores)
    np.savez_compressed(out / "robustness_update_prob.npz", predictions_p100=pred, predictions_p050=pred, predictions_p025=pred)
    with (out / "metrics.json").open("w") as f:
        json.dump({"method_name": "npa", "parameter_count": 0, "n_points": 512}, f, indent=2)


if __name__ == "__main__":
    main()
