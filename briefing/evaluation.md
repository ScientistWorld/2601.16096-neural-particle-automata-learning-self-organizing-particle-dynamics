# Evaluation

## How a method is scored

A method is scored by running its predictor. The evaluator never reads numbers a method writes about itself.

A submission is a directory `checkpoints/<name>/` containing `predictor.json`:

```json
{"command": ["python", "path/to/predict.py", "--weights", "{run_dir}/model.pt"],
 "runs": ["seed0", "seed1", "seed2"]}
```

- `runs` is optional and defaults to `["."]`. It lists sub-directories, for example independently trained seeds.
- For each run, the evaluator substitutes `{run_dir}` and `{submission_dir}` and appends `--input IN.npz --output OUT.npz`.
- The command runs from the workspace root.
- `IN.npz` holds `points`, float32 `(M, N, 2)`. The predictor writes `OUT.npz` with `scores`, a finite `(M, 10)` array.
- One evaluator call presents three batches of clouds: N = 512, 256 and 128.

Any directory with a `predictor.json` is scored, except names starting with `_` or `.`.

- **Multiple runs:** a submission's score on each metric is the mean over its runs.
- **Failure:** if any run fails, the submission fails and gets 0.0 on every metric. A run fails if:
  - the predictor exits non-zero or writes missing, non-finite or wrongly shaped scores; or
  - it breaks the storage budget below.

## Constraints (checked by the evaluator, failure = 0.0 everywhere)

- **Stored values ≤ 32,768 per run.** Everything under the run directory is counted, plus any files in the submission directory outside its runs:
  - Numeric arrays in `.pt/.pth/.ckpt/.npz/.npy/.safetensors` files: one value per element, whatever the numeric dtype. A saved tensor view counts its whole storage.
  - Strings, byte arrays, names and metadata inside those files: one value per character or byte.
  - Any other file: one value per byte.

  The paper's model has about 28k parameters. Keep only what the predictor needs in a run directory; logs belong elsewhere.
- **Files ≤ 256 KiB per run** on disk.
- **Self-contained prediction.** While the hidden test's predictors run, the training data (`data/downloads/`) and the test files are moved out of reach. A predictor may use only its submission directory and source code.

## Metrics

**`pointmnist_classification`** (512-point clouds; weight 0.75):

| metric | coefficient | meaning |
|---|---|---|
| `test_accuracy` (primary) | 1.0 | fraction whose single highest score is the true digit |
| `balanced_accuracy` | 0.25 | mean per-digit recall |
| `worst_class_recall` | 0.15 | lowest per-digit recall |
| `mean_reciprocal_rank` | 0.2 | 1 / rank of the true digit; ties are ranked pessimistically |

**`pointmnist_resolution_robustness`** (weight 0.25; the same submitted predictor, on other digits):

| metric | coefficient | meaning |
|---|---|---|
| `accuracy_256_points` (primary) | 1.0 | accuracy on 256-point clouds |
| `accuracy_128_points` | 0.5 | accuracy on 128-point clouds |

All metrics are higher-is-better. A submission's rank is Σ |coefficient| × (normalised improvement over the reference).

## Slices

| slice | script | digits | 512 / 256 / 128 points |
|---|---|---|---|
| dev (visible) | `scripts/evaluate_train.sh` → `scoring/scores_train.json` | MNIST **training** images 55,000–59,999 | 3,000 / 1,000 / 1,000 |
| hidden test | `scripts/evaluate_test.sh` → `scoring/scores_test.json` | MNIST **test** split, all 10,000 | 6,000 / 2,000 / 2,000 |

In both slices the three subsets hold disjoint digits. Clouds are presented in a shuffled order with shuffled points, and labels are read only after all predictors have returned.

- **Dev slice:** intended for model selection, so do not train on training images 55,000–59,999 if you want honest dev numbers.
- **Hidden test:** for final scoring only.
- `scripts/evaluate.sh` writes the dev-slice scores to `scoring/scores.json`.

Both scripts take no arguments and score every submission under `checkpoints/`.

## Reference points (hidden test)

| submission | test_accuracy | worst_class_recall | accuracy_256_points | accuracy_128_points |
|---|---|---|---|---|
| paper (all 10,000 digits, 512 points) | 0.9842 | — | — | — |
| gym reference `npa` (mean of 3 seeds) | 0.9765 | 0.9408 | 0.9707 | 0.8808 |
| simple point-set baseline `pointnet_small` | 0.8580 | 0.6914 | 0.8655 | 0.8515 |
| constant scores (all ties) | 0.0 | 0.0 | 0.0 | 0.0 |

**Seed noise of the reference** (sd over 3 seeds): 0.0006 for `test_accuracy`, 0.003 for `accuracy_256_points`, 0.010 for `accuracy_128_points`. To claim an improvement, compare per seed against the reference, paired, and beat it by more than this noise.
