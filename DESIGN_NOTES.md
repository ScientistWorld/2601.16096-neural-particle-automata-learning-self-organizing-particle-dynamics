# Train/Test Evaluation Design Notes

## Checks Performed

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; train dispatches to `eval/train/` and writes `scoring/scores_train.json`, while test dispatches to `eval/test/` and writes `scoring/scores_test.json`.
- Checked the split evaluators for method attachment. Both read submitted prediction artifacts and metadata from checkpoint or explicit paths; neither imports from `method/` or regenerates the paper method inline.
- Checked for train/test cross-imports and hardcoded method defaults. The scripts enumerate scoreable checkpoint directories or consume explicit artifact paths, and test can restrict itself to the method keys recorded by train.
- Checked nonzero metric entries in `scoring/reference.json` for paper-agreement naming or formulas. The metrics measure classification quality, model/input scale, evaluated sample count, and update-probability behavior rather than distance from published numbers.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both evaluation scripts.

## Changes Made

- Fixed a missing-metric loophole in both split evaluators. `update_prob_0_50_accuracy`, `update_prob_0_25_accuracy`, and `update_prob_stability` are now always emitted. If a method does not provide the optional robustness artifact, those metrics score `0.0` instead of disappearing from the score file.
- Added required `description` fields to every metric in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- The train/test split is a stratified complementary half of the first 2,000 PointMNIST test examples. This is lightweight and catches per-example tuning, but it is still a relatively small IID split; if runner time allows, increasing artifact coverage toward the full 10,000 MNIST test examples would make shortcut detection sharper.
- Update-probability metrics depend on a `robustness_update_prob.npz` artifact with `predictions_p100`, `predictions_p050`, and `predictions_p025`. Missing artifacts now receive explicit zero scores, but the runner should confirm future method documentation makes this artifact contract clear.
- `parameter_count_k` is read from submitted metadata, not recomputed from arbitrary model code. This is necessary for method independence but remains audit-sensitive.
