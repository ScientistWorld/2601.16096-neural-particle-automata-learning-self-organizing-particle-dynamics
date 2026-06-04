# Experiment Overview

## pointmnist_classification

This experiment tests whether the reproduced system solves the paper's PointMNIST benchmark. It measures final digit-classification accuracy on held-out point clouds generated from MNIST test images using the benchmark preprocessing.

The same experiment records model size and point count so future improvements cannot be scored only by increasing capacity or changing the input resolution.

Current reproduced scores use 512 particles, matching the paper's PointMNIST particle count, on a 10,000-train-example and 2,000-test-example subset chosen to keep the dense PyTorch implementation within the job budget. The saved validation-selected NPA checkpoint reaches 87.85% accuracy against a 61.8% PointNet-style sanity baseline.
