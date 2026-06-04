#!/usr/bin/env python3
"""Score the held-out test slice of PointMNIST prediction artifacts.

This evaluator is intentionally independent from eval/train/. When
scoring/scores_train.json exists, the held-out pass evaluates exactly the same
method keys recorded there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


EXPERIMENT = "pointmnist_classification"
SPLIT_SEED = 260116096
SLICE = "test"


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def load_labels(data_dir: Path, n_points: int, test_size: int | None) -> np.ndarray:
    with np.load(data_dir / f"pointmnist_test_{n_points}.npz") as data:
        labels = data["labels"].astype(np.int64)
    if test_size is not None:
        labels = labels[:test_size]
    return labels


def stratified_indices(labels: np.ndarray, seed: int) -> np.ndarray:
    selected: list[np.ndarray] = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        idx = np.asarray(
            sorted(
                idx.tolist(),
                key=lambda item: hashlib.blake2b(f"{seed}:{int(item)}".encode(), digest_size=8).digest(),
            ),
            dtype=np.int64,
        )
        selected.append(idx[idx.shape[0] // 2 :])
    return np.sort(np.concatenate(selected)).astype(np.int64)


def class_recalls(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    recalls = []
    for label in np.unique(labels):
        mask = labels == label
        recalls.append(float((predictions[mask] == label).mean()))
    return np.asarray(recalls, dtype=np.float64)


def class_probabilities(pred_data: np.lib.npyio.NpzFile, n_examples: int) -> np.ndarray:
    if "probabilities" in pred_data:
        probs = pred_data["probabilities"].astype(np.float64)[:n_examples]
    elif "logits" in pred_data:
        logits = pred_data["logits"].astype(np.float64)[:n_examples]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    else:
        raise ValueError("prediction artifact must include logits or probabilities for calibration metrics")

    if probs.shape != (n_examples, 10):
        raise ValueError(f"class score array has shape {probs.shape}, expected {(n_examples, 10)}")
    if not np.isfinite(probs).all():
        raise ValueError("class score array contains non-finite values")
    row_sums = probs.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("class probabilities must have positive row sums")
    return probs / row_sums


def calibration_metrics(labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probabilities, 1e-12, 1.0)
    true_prob = clipped[np.arange(labels.shape[0]), labels]
    confidences = clipped.max(axis=1)
    correctness = predictions == labels
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        if upper >= 1.0:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)
        if mask.any():
            ece += float(mask.mean() * abs(correctness[mask].mean() - confidences[mask].mean()))
    return {
        "negative_log_likelihood": float(-np.log(true_prob).mean()),
        "expected_calibration_error": float(ece),
    }


def score_predictions(
    metrics_path: Path,
    predictions_path: Path,
    labels: np.ndarray,
    split_idx: np.ndarray,
    robustness_path: Path | None,
) -> dict[str, float]:
    metadata = load_json(metrics_path)
    with np.load(predictions_path) as pred_data:
        predictions = pred_data["predictions"].astype(np.int64)
        probabilities = class_probabilities(pred_data, labels.shape[0])
    if predictions.shape[0] < labels.shape[0]:
        raise ValueError(
            f"{predictions_path} has {predictions.shape[0]} predictions but expected at least {labels.shape[0]}"
        )
    predictions = predictions[: labels.shape[0]]
    slice_labels = labels[split_idx]
    slice_predictions = predictions[split_idx]
    slice_probabilities = probabilities[split_idx]
    recalls = class_recalls(slice_labels, slice_predictions)
    result = {
        "test_accuracy": float((slice_predictions == slice_labels).mean()),
        "balanced_accuracy": float(recalls.mean()),
        "worst_class_recall": float(recalls.min()),
        "parameter_count_k": float(metadata["parameter_count"]) / 1000.0,
        "n_points": float(metadata.get("n_points", 512)),
        "test_examples": float(split_idx.shape[0]),
        "update_prob_0_50_accuracy": 0.0,
        "update_prob_0_25_accuracy": 0.0,
        "update_prob_stability": 0.0,
    }
    result.update(calibration_metrics(slice_labels, slice_predictions, slice_probabilities))

    if robustness_path is not None and robustness_path.exists():
        with np.load(robustness_path) as robust:
            reference = robust["predictions_p100"].astype(np.int64)[: labels.shape[0]]
            if reference.shape[0] != labels.shape[0]:
                raise ValueError(
                    f"{robustness_path}:predictions_p100 has {reference.shape[0]} usable predictions"
                )
            agreements = []
            for tag, metric_name in [
                ("p050", "update_prob_0_50_accuracy"),
                ("p025", "update_prob_0_25_accuracy"),
            ]:
                key = f"predictions_{tag}"
                if key in robust:
                    pred = robust[key].astype(np.int64)[: labels.shape[0]]
                    if pred.shape[0] != labels.shape[0]:
                        raise ValueError(f"{robustness_path}:{key} has {pred.shape[0]} usable predictions")
                    result[metric_name] = float((pred[split_idx] == slice_labels).mean())
                    agreements.append(pred[split_idx] == reference[split_idx])
            if agreements:
                result["update_prob_stability"] = float(np.stack(agreements, axis=0).all(axis=0).mean())
    return result


def add_artifact(
    artifacts: dict[str, dict[str, str]],
    name: str,
    metrics: str | None,
    predictions: str | None,
    robustness: str | None = None,
) -> None:
    if not metrics or not predictions:
        return
    entry = {"metrics": metrics, "predictions": predictions}
    if robustness:
        entry["robustness"] = robustness
    artifacts[name] = entry


def slugify_method_name(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._-").lower()
    return slug or "method"


def canonical_method_name(path_name: str, metadata: dict[str, Any]) -> str:
    declared = metadata.get("method_name") or metadata.get("method") or metadata.get("name")
    if isinstance(declared, str) and declared.strip():
        return slugify_method_name(declared)

    # Preserve the original reproduction's reference method keys while still
    # allowing future checkpoint directories to appear under their own names.
    if re.fullmatch(r"pointmnist_npa(?:_(?:128|256|512))?(?:_(?:valselected|corrected))?", path_name):
        return "npa"
    if re.fullmatch(r"pointmnist_pointnet(?:_(?:128|256|512))?(?:_corrected)?", path_name):
        return "pointnet_small"
    return slugify_method_name(path_name)


def artifact_priority(path_name: str) -> int:
    # Keep automatic discovery aligned with eval/train when multiple current
    # reproduction checkpoints map to the same reference method.
    if "valselected" in path_name:
        return 30
    if "corrected" in path_name:
        return 20
    return 10


def discover_artifacts(checkpoints_dir: Path, n_points: int) -> dict[str, dict[str, str]]:
    artifacts: dict[str, dict[str, str]] = {}
    priorities: dict[str, int] = {}
    if not checkpoints_dir.exists():
        return artifacts
    for path in sorted(checkpoints_dir.iterdir()):
        if not path.is_dir():
            continue
        metrics = path / "metrics.json"
        predictions = path / "predictions.npz"
        if not metrics.exists() or not predictions.exists():
            continue
        try:
            metadata = load_json(metrics)
        except (json.JSONDecodeError, OSError):
            continue
        artifact_points = int(metadata.get("n_points", n_points))
        if artifact_points != n_points:
            continue
        method_name = canonical_method_name(path.name, metadata)
        robustness = path / "robustness_update_prob.npz"
        entry = {"metrics": str(metrics), "predictions": str(predictions)}
        if robustness.exists():
            entry["robustness"] = str(robustness)
        priority = artifact_priority(path.name)
        if method_name not in artifacts or priority >= priorities[method_name]:
            artifacts[method_name] = entry
            priorities[method_name] = priority
    return artifacts


def train_methods_and_artifacts(train_scores: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    if not train_scores.exists():
        return [], {}
    scores = load_json(train_scores)
    experiment = scores.get("experiments", {}).get(EXPERIMENT, {})
    methods = list(experiment.get("results", {}).keys())
    artifacts = scores.get("_artifacts", {})
    return methods, artifacts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npa-metrics")
    parser.add_argument("--npa-predictions")
    parser.add_argument("--npa-robustness")
    parser.add_argument("--baseline-metrics")
    parser.add_argument("--baseline-predictions")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--data-dir", default="data/pointmnist")
    parser.add_argument("--n-points", type=int, default=512)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--out", default="scoring/scores_test.json")
    args = parser.parse_args()

    artifacts = discover_artifacts(Path(args.checkpoints_dir), args.n_points)
    add_artifact(artifacts, "npa", args.npa_metrics, args.npa_predictions, args.npa_robustness)
    add_artifact(artifacts, "pointnet_small", args.baseline_metrics, args.baseline_predictions)

    train_methods, train_artifacts = train_methods_and_artifacts(Path(args.train_scores))
    artifacts.update(train_artifacts)
    if train_methods:
        missing = [name for name in train_methods if name not in artifacts]
        if missing:
            raise FileNotFoundError(
                "Held-out test could not resolve artifacts for train-scored methods: "
                + ", ".join(sorted(missing))
            )
        artifacts = {name: artifacts[name] for name in train_methods}
    elif not artifacts:
        raise FileNotFoundError(
            "No scoreable prediction artifacts found. Run evaluate_train.sh first or provide explicit paths."
        )

    labels = load_labels(Path(args.data_dir), args.n_points, args.test_size)
    split_idx = stratified_indices(labels, args.split_seed)

    results: dict[str, dict[str, float]] = {}
    score_artifacts: dict[str, dict[str, str]] = {}
    for name, artifact in artifacts.items():
        robustness = artifact.get("robustness")
        result = score_predictions(
            Path(artifact["metrics"]),
            Path(artifact["predictions"]),
            labels,
            split_idx,
            Path(robustness) if robustness else None,
        )
        results[name] = result
        score_artifacts[name] = artifact

    scores = {
        "_metadata": {
            "slice": SLICE,
            "split": "stratified_complementary_half",
            "split_seed": float(args.split_seed),
            "n_points": float(args.n_points),
            "label_pool_examples": float(labels.shape[0]),
        },
        "_artifacts": score_artifacts,
        "experiments": {EXPERIMENT: {"results": results}},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
