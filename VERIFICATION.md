# Verification Report

## Assessment (hardening iteration, 2026-12-10)

**Method fidelity.** The reproduction implements the paper's NPA for PointMNIST:

- SPH Poly6/Spiky perception with the corrected gradient and detach trick, log-scaling, the shared 66→256→16 update MLP, and stochastic updates with p = 0.5;
- a per-particle readout averaged over particles, 28,186 parameters;
- pool-based NCA training with the per-particle L2 loss;
- the paper's Table 3 recipe at full scale: 512 points, batch 64, 50k iterations, lr 1e-3, wd 0.1, pool 1024, T ∈ [12, 24].

The matrix-form SPH equals the pairwise form to 1e-9 in float64 (`method/check_sph_equivalence.py`, run in every job).

**Results** (hidden test, 3 seeds):

- 97.65% ± 0.06% at 512 points (paper 98.42%);
- 97.07% at 256 points and 88.08% at 128 points;
- simple baseline: 85.80%.

**Evaluation.** Predictors are run by the evaluator, and every number is computed from their scores. The budgets and the data guard are enforced; failures score 0.0 everywhere. Variants and shortcut probes are in `HARDENING.md`.

## Checks

- `python validate.py --post-design`: all checks pass.
- `scripts/download.sh` fetches MNIST from a public mirror with idempotent `curl` commands. The hidden test's t10k files are committed under `eval/test/mnist/` and checksummed.
- No committed `shared/` references. The root holds only markdown, `validate.py`, `action.yaml` and the standard directories.

## Judgment

- Milestone: core_claim_plus (paper's method at paper scale; core accuracy claim reproduced within 0.8 points, plus the cross-resolution experiment).
- Ready for gym use: yes.
- Key limitation: there is still a 0.8-point gap to the paper's accuracy. The protocol cannot rule out shortcuts that read data stored outside the submission (see `HARDENING.md` §5).
