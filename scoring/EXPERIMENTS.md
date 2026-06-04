# Experiment Overview

## pointmnist_classification

This experiment tests whether the reproduced system solves the paper's PointMNIST benchmark. It measures final digit-classification accuracy on held-out point clouds generated from MNIST test images using the benchmark preprocessing.

The same experiment records model size and point count so future improvements cannot be scored only by increasing capacity or changing the input resolution. It also records inference-time update-probability behavior when the submitted method provides the optional robustness artifact, because the paper emphasizes that learned NPA dynamics should remain stable when fewer particles update on each step.

Current reproduced scores use 512 particles, matching the paper's PointMNIST particle count, on a 10,000-train-example and 2,000-test-example subset chosen to keep the dense PyTorch implementation within the job budget. The `test_examples` metric records this deviation from the paper's full 10,000-example test-set result. The saved validation-selected NPA checkpoint reaches 95.3% accuracy against a 61.8% PointNet-style sanity baseline. The same checkpoint reaches 96.85% accuracy at update probability 0.50, 93.65% accuracy at update probability 0.25, and 92.9% prediction stability across the scored update probabilities.
