# Evaluation Targets

## pointmnist_classification

Tests whether a reproduced system solves the paper's central PointMNIST digit-classification task under the benchmark preprocessing.

- **Primary metric:** `test_accuracy` (higher is better)
- **Constraint metric:** `parameter_count_k` (lower is better, subject to maintaining competitive accuracy)
- **Constraint metric:** `n_points` (must remain at the benchmark setting unless explicitly running a scaled smoke test)
- **Additional behavior metric:** `update_prob_0_50_accuracy` and `update_prob_0_25_accuracy` measure whether the trained particle system remains useful when the stochastic update probability is changed at inference time, as discussed in the paper's NPA properties section.
- **Additional behavior metric:** `update_prob_stability` measures whether lower-probability stochastic rollouts preserve the deterministic final prediction.
- **How to run:** train the submitted method on PointMNIST, run inference on the held-out PointMNIST test split, and write the metrics to `scoring/scores.json` through `scripts/evaluate.sh`.
