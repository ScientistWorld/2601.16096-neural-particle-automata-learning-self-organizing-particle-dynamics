# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 17:08] - core_claim_plus
- Re-read the paper's PointMNIST protocol and confirmed the benchmark target: 512 particles, epsilon 0.1, 16 state channels, width 256, L2 one-hot loss, stochastic local updates, and 98.42% paper-reported test accuracy.
- Audited the existing workspace implementation and confirmed it implements the paper's SPH-based NPA computation for PointMNIST rather than a surrogate: local Poly6 smoothing, Spiky gradients, corrected SPH state gradients, density-gradient perception, shared iterative update MLP, stochastic masks, persistent state-pool training, and prediction artifacts.
- Re-ran `python validate.py --compare`; scoring and structure checks passed, including method/eval separation and artifact-based evaluation.
- Current scored artifact: 512-particle validation-selected NPA checkpoint at 95.3% held-out accuracy versus a 61.8% PointNet-style sanity baseline, with parameter count, point count, class-balance metrics, and update-probability robustness recorded.
- Fixed the reusable script path so `scripts/method.sh` regenerates update-probability robustness artifacts and `scripts/run.sh` smoke-tests method and baseline training from fresh temporary outputs instead of relying only on ignored checkpoints.

## Stop Justification

Not stopping in this turn; submitting a short smoke job to verify the refreshed script path in the compute container.
