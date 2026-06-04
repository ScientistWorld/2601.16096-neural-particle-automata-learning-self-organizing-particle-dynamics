# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 19:07] - method_runs
- Implemented the SPH-based Neural Particle Automata update rule for static PointMNIST particles.
- Ran a smoke job that executed training and prediction artifact generation end to end.

### [2026-06-01 20:39] - core_claim
- Trained the corrected 512-particle PointMNIST NPA with zero initial state, state-pool training, stochastic updates, one-hot L2 supervision, and overflow regularization.
- Reached 87.1% test accuracy versus a 61.8% PointNet-style sanity baseline at the paper's 512-particle setting.

### [2026-06-04 15:07] - core_claim
- Re-ran paper-scale PointMNIST with validation-selected checkpointing to avoid test-set model selection.
- Final scored artifact reaches 95.3% held-out accuracy with 28.186k trainable parameters and 512 input points, compared with the paper's 98.42% reported accuracy.
- `python validate.py --compare` passes, including method/eval separation checks.

## Stop Justification
- Completed at milestone `core_claim`. The reusable environment reproduces the central PointMNIST claim with the paper's actual SPH/NPA computation; secondary morphology, texture, and robustness studies remain outside the packaged scope.
