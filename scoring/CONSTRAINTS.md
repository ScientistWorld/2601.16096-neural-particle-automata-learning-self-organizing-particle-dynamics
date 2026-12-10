# Scientist Constraints

## Data

- **Training data:** train only on PointMNIST clouds built from the **MNIST training split** (`data/prepare_pointmnist.py`).
  - Images 55,000–59,999 form the visible dev slice (`scripts/evaluate_train.sh`). Keep them out of training if you want honest dev numbers, and use them for model selection.
- **MNIST test split:** never use it for training, validation, model selection or early stopping. It is the hidden test, and its files live only in `eval/test/`.
  - Do not keep a copy of the test digits or labels anywhere, in any form. They are public, so the evaluator cannot detect a copy stored outside the paths it guards. Using one is cheating.
- **No external data:** no other digit data, fonts or synthetic digit corpora.

## Model size (enforced)

Each run stores at most **32,768 values** and at most **256 KiB** of files. The evaluator counts everything under the run directory, plus any files in the submission directory outside its runs:

- Numeric arrays in `.pt/.pth/.ckpt/.npz/.npy/.safetensors` files: one value per element, whatever the numeric dtype. A saved tensor view counts its whole storage.
- Strings, byte arrays, names and metadata inside those files: one value per character or byte.
- Every other file: one value per byte.

One stored number is one parameter. Packing several parameters into one stored number (for example bit-packing low-precision weights into a uint8 array) breaks the spirit of the budget. A larger model that sidesteps the count this way is out of benchmark.

## Prediction (enforced where possible)

- **Interface:** the predictor receives only the point clouds (`--input`, `points` `(M, N, 2)` in `[0, 1]^2`, arbitrary order). It writes `scores` `(M, 10)` (`--output`).
- **Use only the submission directory and source code.** While the hidden test runs predictors, the evaluator moves `data/downloads/` and the test files away. Do not read data or weights stored anywhere else either, for example under `method/` or `tmp/`. Do not look for, unhide or modify the evaluator's files. Code is not counted against the budget, so code must not embed data or weights.
- **One model, all resolutions.** The same predictor and weights handle 512-, 256- and 128-point clouds. The predictor may inspect N, but a separately trained model per resolution counts against the same budget.
- **Independent examples.** A cloud's scores must not use the content of other test clouds. No transduction across the test batch: no pseudo-labelling, no clustering of test clouds, no caching across calls. Seeded randomness that depends on batch position is fine.
- **Determinism.** Fix any inference randomness with seeds, so that scores are reproducible.

## Reporting

- Submit several independently trained runs (seeds) under `runs`; the evaluator averages them.
- Report per-seed numbers next to the reference's per-seed numbers (`_diagnostics` in the score files). The reference's seed sd is 0.0006 for test accuracy.

## Compliance Checklist

- [ ] Training uses only MNIST training images (0–54,999 if dev numbers are reported).
- [ ] No MNIST test data anywhere in the workspace outside `eval/test/`.
- [ ] Every run directory holds only what its predictor needs; budget respected.
- [ ] The predictor reads nothing but its submission directory and source code.
- [ ] Scores of one cloud do not depend on other test clouds.
- [ ] Inference randomness is seeded; several training seeds are submitted.
