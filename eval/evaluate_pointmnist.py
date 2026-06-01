#!/usr/bin/env python3
"""Evaluate saved PointMNIST reproduction metrics into scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_metrics(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def maybe_result(path: Path) -> dict | None:
    if not path.exists():
        return None
    m = load_metrics(path)
    return {
        "test_accuracy": float(m["test_accuracy"]),
        "parameter_count_k": float(m["parameter_count"]) / 1000.0,
        "n_points": float(m.get("n_points", 512)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npa-metrics", default="checkpoints/pointmnist_npa/metrics.json")
    parser.add_argument("--baseline-metrics", default="checkpoints/pointmnist_pointnet/metrics.json")
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}
    npa = maybe_result(Path(args.npa_metrics))
    if npa:
        results["npa"] = npa
    pointnet = maybe_result(Path(args.baseline_metrics))
    if pointnet:
        results["pointnet_small"] = pointnet

    scores = {"experiments": {"pointmnist_classification": {"results": results}}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
