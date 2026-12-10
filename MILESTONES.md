# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 17:08] - core_claim_plus
- Re-read the paper's PointMNIST protocol and confirmed the benchmark target: 512 particles, epsilon 0.1, 16 state channels, width 256, L2 one-hot loss, stochastic local updates, and 98.42% paper-reported test accuracy.
- Audited the existing workspace implementation and confirmed it implements the paper's SPH-based NPA computation for PointMNIST rather than a surrogate: local Poly6 smoothing, Spiky gradients, corrected SPH state gradients, density-gradient perception, shared iterative update MLP, stochastic masks, persistent state-pool training, and prediction artifacts.
- Re-ran `python validate.py --compare`; scoring and structure checks passed, including method/eval separation and artifact-based evaluation.
- Current scored artifact: 512-particle validation-selected NPA checkpoint at 95.3% held-out accuracy versus a 61.8% PointNet-style sanity baseline, with parameter count, point count, class-balance metrics, and update-probability robustness recorded.
- Fixed the reusable script path so `scripts/method.sh` regenerates update-probability robustness artifacts and `scripts/run.sh` smoke-tests method and baseline training from fresh temporary outputs instead of relying only on ignored checkpoints.

### [2026-06-04 17:14] - core_claim_plus
- Verified the latest completed scheduler job `4cdf3442-e03` passed, but it ran before the fresh-output smoke script was committed.
- Confirmed the committed `scripts/run.sh` now compiles the code, prepares a 128-point PointMNIST cache, trains fresh tiny baseline and NPA outputs under `tmp/`, regenerates robustness predictions, and validates scoring.
- Local shell syntax checks, Python bytecode compilation, and `python validate.py --compare` pass; `scripts/evaluate.sh` requires the container Python because login Python lacks runtime packages such as `numpy`.

### [2026-06-04 17:19] - core_claim_plus
- Reviewed failed smoke job `29582a4a-c7d`: baseline training completed, but baseline-only evaluation accidentally loaded the default 512-point NPA predictions and failed against the 128-example smoke labels.
- Fixed the evaluator/script interface so artifact paths can be explicitly disabled, `scripts/baseline.sh` scores baseline-only outputs without stale NPA defaults, and `scripts/method.sh` includes baseline artifacts only through an explicit `BASELINE_OUT_DIR`.
- Updated `scripts/run.sh` and `scripts/reproduce.sh` to pass matching baseline artifacts when combined scoring is desired.

### [2026-06-04 17:22] - core_claim_plus
- Retry smoke job `497b9d83-e82` completed successfully in the compute container.
- The job trained fresh 128-point PointNet and NPA smoke outputs under `tmp/`, regenerated NPA robustness artifacts, and wrote both baseline-only and combined method/baseline smoke scores without stale artifact leakage.
- Container validation passed for reference-only checks and for the final 512-point scored reproduction: NPA 95.3% held-out accuracy versus 61.8% PointNet-style sanity baseline, with parameter count, point count, class-balance, and update-probability robustness metrics.

### [2026-06-04 17:36] - core_claim_plus
- Completed the train/test split scoring pass over the final 512-point validation-selected artifacts.
- The visible train half and held-out test half both score canonical `npa` and `pointnet_small` method keys with complete metric coverage and no null values.
- Corrected an invalid probability-calibration metric discovered during the first split run: NPA emits MSE-style class scores, so the split evaluators now use class-score mean reciprocal rank instead of softmax NLL/ECE.
- Final split results remain consistent with the core claim: NPA train/test accuracy is 95.49%/95.11% versus PointNet 62.39%/61.22%, with closely matched train/test MRR and the existing compact-model, point-count, and stochastic-update constraints.

### [2026-06-04 17:44] - core_claim_plus
- Launched parallel audits of algorithm fidelity and evaluation packaging.
- Algorithm audit found no method-substitution issue: the PointMNIST code implements SPH-based NPA perception, the detached corrected gradient, shared iterative update MLP, stochastic masks, state-pool training, and per-particle consensus classification.
- Packaging audit found that the main evaluator omitted the declared `mean_reciprocal_rank` metric and that `scripts/run.sh` only rescored existing ignored checkpoints.
- Fixed the main evaluator to compute MRR from saved logits/probabilities and changed `scripts/run.sh` to run a fresh 512-point reproduction into dedicated checkpoint directories before scoring and validation.

### [2026-06-04 17:49] - core_claim_plus
- Completed final verification of folder structure, method/evaluation separation, download URL validity, scoring coverage, and train/test split artifacts.
- Removed method-specific wording from strictly method-agnostic gym documents and regenerated `scoring/scores.json` from saved prediction artifacts so it includes the declared mean reciprocal rank metric.
- `python validate.py --compare` passes after the final audit.

### [2026-06-04 17:51] - core_claim_plus
- Ran a final paper-summary cross-check with a parallel explorer agent: the paper reports PointMNIST NPA accuracy of 98.42%, but no quantitative baseline table, so the local `pointnet_small` entry remains a reproduced sanity baseline rather than a copied paper result.
- Re-ran `python validate.py --compare`; all scoring and structure checks pass with NPA 95.3% held-out accuracy on the 512-point/2,000-example reproduction slice versus 61.8% for the sanity baseline.
- Confirmed no further job is needed: the core PointMNIST method, method-independent evaluator, download/environment scripts, documentation, and final action state are packaged.

### [2026-06-04 17:55] - core_claim_plus
- Completed the final verification pass for gym readiness, including folder structure, method/problem separation, score design, train/test artifacts, download URL validity, and committed-code portability.
- Added a generic artifact interface to the main evaluator so future methods can be scored under their own names without changing `eval/`.
- Re-ran static compilation and `python validate.py --compare`; all checks pass.

### [2026-12-10] - core_claim_plus (hardening)
- Restored the paper's PointMNIST recipe at full scale (Table 3): 50k iterations, batch 64, 55k training digits, inference p = 0.5. The reference is the mean of 3 seeds.
- Hidden test: 97.65% ± 0.06% at 512 points, 97.07% at 256 and 88.08% at 128, versus 85.80% for the baseline (paper: 98.42%).
- Rebuilt evaluation around predictors run by the evaluator:
  - computed storage budgets;
  - a data guard;
  - failure scores 0.0 everywhere;
  - a dev slice drawn from MNIST training images.
- Variant and shortcut probes are in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
