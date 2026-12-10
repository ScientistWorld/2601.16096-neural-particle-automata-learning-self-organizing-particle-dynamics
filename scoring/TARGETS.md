# Evaluation Targets

All targets are measured by `eval/train/` (dev slice, `scoring/scores_train.json`) and `eval/test/` (hidden test, `scoring/scores_test.json`). Each runs every submission's predictor. Reference values below are hidden-test means over 3 seeds of the gym reference.

## pointmnist_classification (weight 0.75)

The paper's central PointMNIST result: 98.42% test accuracy at 512 points.

| metric | role | coef | gym reference | baseline |
|---|---|---|---|---|
| `test_accuracy` | primary benefit | 1.0 | 0.9765 | 0.8580 |
| `balanced_accuracy` | per-digit uniformity | 0.25 | 0.9764 | 0.8551 |
| `worst_class_recall` | per-digit uniformity (constraint: no digit sacrificed) | 0.15 | 0.9408 | 0.6914 |
| `mean_reciprocal_rank` | ranking quality of the scores | 0.2 | 0.9866 | 0.9173 |

## pointmnist_resolution_robustness (weight 0.25)

The paper's claim that its local rule generalises across particle counts, measured on PointMNIST with the unchanged model. It acts as a constraint on the classification gain: a gain that only holds at one density is penalised here.

| metric | role | coef | gym reference | baseline |
|---|---|---|---|---|
| `accuracy_256_points` | primary | 1.0 | 0.9707 | 0.8655 |
| `accuracy_128_points` | stress test | 0.5 | 0.8808 | 0.8515 |

## Hard constraints (pass/fail; failure = 0.0 on every metric)

- **Compactness:** at most 32,768 stored values per run (the paper's model has 28,186 parameters), counted by the evaluator from the files. At most 256 KiB of files per run.
- **Self-contained prediction:** no training data or test files are reachable while the hidden test's predictors run.
- **Well-formed output:** the predictor exits 0 and writes finite scores of shape (M, 10). A tie at the top counts as wrong.

## How to run

1. Train on the MNIST training split, images 0–54,999 for honest dev numbers.
2. Write `checkpoints/<name>/predictor.json`.
3. Run `scripts/evaluate_train.sh` (dev) and `scripts/evaluate_test.sh` (hidden test).

To claim an improvement, compare per seed against the reference and exceed the seed noise: sd 0.0006 for `test_accuracy`, 0.003 at 256 points, 0.010 at 128 points.
