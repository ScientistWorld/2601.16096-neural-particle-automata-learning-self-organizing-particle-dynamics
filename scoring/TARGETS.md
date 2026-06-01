# Evaluation Targets

## pointmnist_classification

Tests whether a reproduced system solves the paper's central PointMNIST digit-classification task under the benchmark preprocessing.

- **Primary metric:** `test_accuracy` (higher is better)
- **Constraint metric:** `parameter_count_k` (lower is better, subject to maintaining competitive accuracy)
- **Constraint metric:** `n_points` (must remain at the benchmark setting unless explicitly running a scaled smoke test)
- **How to run:** train the submitted method on PointMNIST, run inference on the held-out PointMNIST test split, and write the metrics to `scoring/scores.json` through `scripts/evaluate.sh`.
