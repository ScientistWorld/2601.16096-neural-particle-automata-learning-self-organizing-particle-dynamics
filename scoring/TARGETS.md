# Evaluation Targets

## pointmnist_classification

Tests whether a reproduced system solves the paper's central PointMNIST digit-classification task under the benchmark preprocessing.

- **Primary metric:** `test_accuracy` (higher is better)
- **Ranking metric:** `mean_reciprocal_rank` (higher is better) checks whether the true digit is ranked near the top of the submitted class scores, even when the top-1 prediction is wrong.
- **Constraint metric:** `parameter_count_k` (lower is better, subject to maintaining competitive accuracy)
- **Constraint metric:** `n_points` (must remain at the benchmark setting unless explicitly running a scaled smoke test)
- **Scope metric:** `test_examples` records how much of the MNIST test split was scored. The paper target uses the full 10,000-example test split; the current dense-SPH reproduction reports a 2,000-example subset for runtime reasons.
- **Additional behavior metric:** `update_prob_0_50_accuracy` and `update_prob_0_25_accuracy` measure whether the trained particle system remains useful when the stochastic update probability is changed at inference time, as discussed in the paper's NPA properties section.
- **Additional behavior metric:** `update_prob_stability` measures whether lower-probability stochastic rollouts preserve the deterministic final prediction.
- **How to run:** train the submitted method on PointMNIST, run inference on the held-out PointMNIST test split, and write the metrics to `scoring/scores.json` through `scripts/evaluate.sh`.
