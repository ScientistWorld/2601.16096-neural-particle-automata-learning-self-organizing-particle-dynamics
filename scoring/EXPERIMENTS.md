# Experiment Overview

## pointmnist_classification

This experiment tests digit classification from fixed-size unordered point clouds generated from held-out MNIST images. It measures final top-1 classification accuracy under the benchmark preprocessing.

The experiment also records model size, point count, and evaluated test-set coverage so improvements cannot be achieved only by increasing capacity, changing input resolution, or scoring a smaller/easier slice. Class-balance metrics check whether performance is uniform across digits, and ranking metrics use submitted class scores to reward useful ordering beyond top-1 accuracy.

Optional stochastic-inference metrics measure whether a submitted classifier remains accurate and stable when fewer update events are applied during inference. These metrics are scored only from submitted prediction artifacts and do not require any particular model architecture.
