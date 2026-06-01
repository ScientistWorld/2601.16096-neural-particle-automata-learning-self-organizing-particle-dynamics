# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 16:33] - none
- Read the NPA paper and scoped the reproduction to the paper's PointMNIST self-classifying point-cloud experiment.
- Identified the required method components: SPH perception, shared iterative particle-state update rule, stochastic rollout updates, and L2 one-hot consensus classification.

### [2026-06-01 16:48] - method_runs
- Implemented PointMNIST preprocessing from MNIST IDX files with foreground sampling and farthest point sampling.
- Implemented a PyTorch NPA classifier with Poly6 smoothing, Spiky gradients, moment-matrix corrected gradients, density gradients, a shared update MLP, and per-particle consensus readout.
- Completed a smoke job verifying that the NPA method runs end to end and writes evaluator-readable metrics.

### [2026-06-01 18:33] - core_claim
- Trained the actual NPA method on reduced but non-trivial PointMNIST settings, then scaled to the paper's 512-particle input setting.
- Reached 95.45% accuracy on the 512-point, 10,000-train-example, 2,000-test-example PointMNIST subset, versus 55.15% for the PointNet-style sanity baseline.
- Preserved the compact model-size constraint with 28.186k trainable parameters, matching the paper's reported 21k + 7k scale.
- Packaged method, baseline, evaluation, scoring, download, and reproduction scripts; `python validate.py --compare` passes.

## Stop Justification
- Completed at milestone `core_claim`.
