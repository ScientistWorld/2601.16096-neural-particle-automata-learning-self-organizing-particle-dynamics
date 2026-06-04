#!/usr/bin/env python3
"""Evaluate PointMNIST predictions into scoring/scores.json.

The evaluator is method-independent: it reads prediction artifacts produced by
the submitted method and compares them with held-out labels loaded from data/.
Metrics JSON files are used only for constraint metadata such as parameter
count and point count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXPERIMENT = "pointmnist_classification"


def load_metrics(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def load_labels(data_dir: Path, n_points: int, test_size: int | None) -> np.ndarray:
    with np.load(data_dir / f"pointmnist_test_{n_points}.npz") as data:
        labels = data["labels"].astype(np.int64)
    if test_size is not None:
        labels = labels[:test_size]
    return labels


def class_recalls(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    recalls = []
    for label in np.unique(labels):
        mask = labels == label
        recalls.append(float((predictions[mask] == label).mean()))
    return np.asarray(recalls, dtype=np.float64)


def mean_reciprocal_rank(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(order.shape[0])[:, None], order] = np.arange(1, order.shape[1] + 1)
    true_ranks = ranks[np.arange(labels.shape[0]), labels].astype(np.float64)
    return float((1.0 / true_ranks).mean())


def optional_path(value: str | None) -> Path | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"", "none", "null", "-"}:
        return None
    return Path(value)


def parse_artifact_spec(spec: str) -> tuple[str, Path, Path, Path | None]:
    """Parse NAME:METRICS:PREDICTIONS[:ROBUSTNESS] for generic submissions."""
    parts = spec.split(":")
    if len(parts) not in {3, 4}:
        raise ValueError(
            "--method entries must have the form NAME:METRICS_JSON:PREDICTIONS_NPZ[:ROBUSTNESS_NPZ]"
        )
    name = parts[0].strip()
    if not name:
        raise ValueError("method name cannot be empty")
    robustness = optional_path(parts[3]) if len(parts) == 4 else None
    return name, Path(parts[1]), Path(parts[2]), robustness


def maybe_result(
    metrics_path: Path | None,
    predictions_path: Path | None,
    labels: np.ndarray,
    robustness_path: Path | None = None,
) -> dict | None:
    if metrics_path is None or predictions_path is None:
        return None
    if not metrics_path.exists() or not predictions_path.exists():
        return None
    m = load_metrics(metrics_path)
    with np.load(predictions_path) as pred_data:
        predictions = pred_data["predictions"].astype(np.int64)
        if "logits" in pred_data:
            scores = pred_data["logits"].astype(np.float64)
        elif "probabilities" in pred_data:
            scores = pred_data["probabilities"].astype(np.float64)
        else:
            raise ValueError(f"{predictions_path} must include logits or probabilities")
    if predictions.shape[0] != labels.shape[0]:
        raise ValueError(
            f"{predictions_path} has {predictions.shape[0]} predictions but expected {labels.shape[0]}"
        )
    if scores.shape != (labels.shape[0], 10):
        raise ValueError(f"{predictions_path} class scores have shape {scores.shape}, expected {(labels.shape[0], 10)}")
    recalls = class_recalls(labels, predictions)
    accuracy = float((predictions == labels).mean())
    result = {
        "test_accuracy": accuracy,
        "balanced_accuracy": float(recalls.mean()),
        "worst_class_recall": float(recalls.min()),
        "mean_reciprocal_rank": mean_reciprocal_rank(labels, scores),
        "parameter_count_k": float(m["parameter_count"]) / 1000.0,
        "n_points": float(m.get("n_points", 512)),
        "test_examples": float(labels.shape[0]),
    }
    if robustness_path is not None and robustness_path.exists():
        with np.load(robustness_path) as robust:
            reference = robust["predictions_p100"].astype(np.int64)
            if reference.shape[0] != labels.shape[0]:
                raise ValueError(
                    f"{robustness_path} has {reference.shape[0]} p=1 predictions but expected {labels.shape[0]}"
                )
            agreements = []
            for tag, metric_name in [
                ("p050", "update_prob_0_50_accuracy"),
                ("p025", "update_prob_0_25_accuracy"),
            ]:
                key = f"predictions_{tag}"
                if key in robust:
                    pred = robust[key].astype(np.int64)
                    if pred.shape[0] != labels.shape[0]:
                        raise ValueError(f"{robustness_path}:{key} has {pred.shape[0]} predictions")
                    result[metric_name] = float((pred == labels).mean())
                    agreements.append(pred == reference)
            if agreements:
                result["update_prob_stability"] = float(np.stack(agreements, axis=0).all(axis=0).mean())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        metavar="NAME:METRICS:PREDICTIONS[:ROBUSTNESS]",
        help=(
            "Score a generic method artifact. May be repeated. Predictions must "
            "be an NPZ containing predictions plus logits or probabilities."
        ),
    )
    parser.add_argument("--npa-metrics", default="checkpoints/pointmnist_npa_512_valselected/metrics.json")
    parser.add_argument("--npa-predictions", default="checkpoints/pointmnist_npa_512_valselected/predictions.npz")
    parser.add_argument("--npa-robustness", default="checkpoints/pointmnist_npa_512_valselected/robustness_update_prob.npz")
    parser.add_argument("--baseline-metrics", default="checkpoints/pointmnist_pointnet_512_corrected/metrics.json")
    parser.add_argument("--baseline-predictions", default="checkpoints/pointmnist_pointnet_512_corrected/predictions.npz")
    parser.add_argument("--data-dir", default="data/pointmnist")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}

    labels = load_labels(Path(args.data_dir), args.n_points, args.test_size)
    npa = maybe_result(
        optional_path(args.npa_metrics),
        optional_path(args.npa_predictions),
        labels,
        optional_path(args.npa_robustness),
    )
    if npa:
        results["npa"] = npa
    pointnet = maybe_result(optional_path(args.baseline_metrics), optional_path(args.baseline_predictions), labels)
    if pointnet:
        results["pointnet_small"] = pointnet
    for spec in args.method:
        name, metrics_path, predictions_path, robustness_path = parse_artifact_spec(spec)
        result = maybe_result(metrics_path, predictions_path, labels, robustness_path)
        if result:
            results[name] = result

    scores = {"experiments": {EXPERIMENT: {"results": results}}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
