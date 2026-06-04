# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 17:15] - core_claim_plus
- Continuation audit reviewed `method/`, `eval/`, `baseline/`, scripts, scoring docs, and environment files.
- Confirmed the implementation is the paper's local SPH/NPA PointMNIST algorithm rather than a surrogate, and that evaluation reads prediction artifacts without importing from `method/`.
- Re-ran `python validate.py --compare`; all scoring and structure checks passed.

### [2026-06-04 17:03] - core_claim_plus
- Validated the packaged PointMNIST NPA reproduction with `python validate.py --compare`.
- Scored a 512-particle validation-selected NPA checkpoint at 95.3% held-out accuracy versus a 61.8% PointNet-style sanity baseline.
- Included constraint and behavior metrics: parameter count, particle count, test-example count, balanced accuracy, worst-class recall, and update-probability robustness.

## Stop Justification
- Completed at milestone `core_claim_plus`.
