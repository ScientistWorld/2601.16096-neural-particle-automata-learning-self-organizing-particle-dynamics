# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 17:06] - core_claim_plus
- Audited the inherited PointMNIST reproduction and confirmed the method implements the paper's NPA computation: local SPH perception, corrected state gradients, stochastic iterative updates, state-pool training, and compact shared MLP adaptation/readout.
- Confirmed previous compute artifacts support the core claim at the paper's 512-particle PointMNIST setting: validation-selected NPA reaches 95.3% on a 2,000-example held-out test subset versus 61.8% for a PointNet-style sanity baseline.
- Fixed the evaluator contract so main scoring computes balanced accuracy and worst-class recall from predictions, and split train/test scoring reports canonical method names from `reference.json`.

## Stop Justification
- Not stopped. A CPU validation job is being submitted to regenerate scoring files and run `python validate.py --compare` inside the compute container.
