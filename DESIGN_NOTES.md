# Train/Test Evaluation Design Notes

## Checks performed

- Confirmed `scripts/evaluate_train.sh` invokes `eval/train/evaluate_pointmnist_split.py` and writes the train evaluator's default `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` invokes `eval/test/evaluate_pointmnist_split.py` and writes the test evaluator's default `scoring/scores_test.json`.
- Checked for `scoring/scores_train.json` and `scoring/scores_test.json`; neither exists.
- Grepped for train/test cross-imports. The only `eval/train` or `eval/test` references found are script entry points and explanatory comments, not imports.
- Checked both shell scripts with `bash -n`; both passed.
- Attempted to open the provided paper markdown path, but it is not present in this workspace. Metric choices were reviewed against the local reproduction docs, constraints, and existing artifact format.

## Changes made

- Replaced probability-calibration metrics with a class-score ranking metric:
  - `mean_reciprocal_rank`
- Added the matching metric definition to `scoring/reference.json` with a modest benefit-style weight.
- The split evaluators now require each `predictions.npz` artifact to contain either `logits` or `probabilities` with shape `(n_examples, 10)`. Existing NPA and PointNet artifacts already include `logits`, so this keeps evaluation lightweight while making prediction-only shortcuts fail explicitly.

## Why this improves shortcut resistance

The first-pass split already re-scored saved method artifacts and used complementary stratified train/test halves, which is appropriate for a lightweight final held-out pass. Its main weakness was that accuracy, balanced accuracy, and worst-class recall all depend only on hard labels. A future method could tune visible-slice hard predictions without producing meaningful class scores. Mean reciprocal rank adds a second view of the same scientific task: whether the submitted classifier ranks the true digit highly, not just whether its top-1 label is right on the visible slice.

The first real run exposed that NLL/ECE were not valid for this reproduction. NPA readouts are trained as MSE-style class scores, while the baseline emits cross-entropy logits, so softmax calibration metrics mostly measured activation scale and loss formulation. Rank-based scoring keeps the anti-shortcut pressure on class scores without assuming calibrated probabilities.

## Runtime concerns for the next iteration

- The new metrics require `logits` or `probabilities`. The runner should verify that all intended scoreable checkpoints include one of those arrays.
- The evaluator still trusts submitted metadata for `parameter_count_k`; that is necessary for method independence but remains manually auditable rather than verifier-derived.
- Because the held-out pass only re-scores saved artifacts, it cannot fully prevent a malicious submission from writing ground-truth labels and matching class scores into `predictions.npz`. A stronger future design would need hidden data or a controlled inference call, but that would be a larger protocol change.
- `update_prob_*` metrics still default to zero when the optional robustness artifact is absent. This intentionally rewards methods that provide the paper-relevant stochastic-update artifact, but the runner should watch for whether this over-penalizes legitimate non-stochastic alternatives.
