# Experiment Overview

Every number is computed by the evaluator from class scores that the submitted predictor writes for clouds it has never seen. A submission that fails a constraint scores 0.0 on every metric of both experiments. Constraints are: the storage budget, a self-contained predictor, and finite well-formed output.

## pointmnist_classification

Can the submitted model tell the ten digits apart from 512-point clouds of held-out MNIST digits? This is the paper's benchmark.

- `test_accuracy` is the headline number, comparable to the paper's 98.42%.
- `balanced_accuracy` and `worst_class_recall` check that the accuracy is spread across digits rather than bought by neglecting a hard digit.
- `mean_reciprocal_rank` rewards ranking the true digit high even when the top choice is wrong. Constant or tied scores get no credit for it.

## pointmnist_resolution_robustness

Does the same submitted model still work when the clouds are sparser? It sees 256-point and 128-point clouds of digits not used in the first experiment, with no retraining and no change to the predictor.

The paper claims its approach generalises across particle counts. This experiment measures that on PointMNIST. It also stops a submission from winning the first experiment with a model that only works at one sampling density. `accuracy_256_points` is the primary metric; `accuracy_128_points` is a harder stress test.
