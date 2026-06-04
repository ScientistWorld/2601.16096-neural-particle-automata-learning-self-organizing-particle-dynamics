# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 17:03] - core_claim_plus
- Validated the packaged PointMNIST NPA reproduction with `python validate.py --compare`.
- Scored a 512-particle validation-selected NPA checkpoint at 95.3% held-out accuracy versus a 61.8% PointNet-style sanity baseline.
- Included constraint and behavior metrics: parameter count, particle count, test-example count, balanced accuracy, worst-class recall, and update-probability robustness.

## Stop Justification
- Completed at milestone `core_claim_plus`.
