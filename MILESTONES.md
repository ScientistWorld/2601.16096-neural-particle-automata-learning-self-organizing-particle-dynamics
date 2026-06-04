# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 17:06] - core_claim_plus
- Audited the inherited PointMNIST reproduction and confirmed the method implements the paper's NPA computation: local SPH perception, corrected state gradients, stochastic iterative updates, state-pool training, and compact shared MLP adaptation/readout.
- Confirmed previous compute artifacts support the core claim at the paper's 512-particle PointMNIST setting: validation-selected NPA reaches 95.3% on a 2,000-example held-out test subset versus 61.8% for a PointNet-style sanity baseline.
- Fixed the evaluator contract so main scoring computes balanced accuracy and worst-class recall from predictions, and split train/test scoring reports canonical method names from `reference.json`.

### [2026-06-04 17:12] - core_claim_plus
- CPU validation job `4cdf3442-e03` completed successfully after the evaluator fix.
- Regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`; all use canonical method names and include class-balance metrics.
- `python validate.py --compare` passed inside the compute container, including method/eval separation, artifact-reading checks, split-score independence, and score comparison.

## Stop Justification
- Completed at milestone `core_claim_plus`. The reusable environment reproduces the paper's PointMNIST core claim at the paper's 512-particle setting and includes additional update-probability robustness scoring; broader morphogenesis and texture experiments remain out of scope for this packaged reproduction.
