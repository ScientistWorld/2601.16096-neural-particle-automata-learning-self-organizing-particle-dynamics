# Train/Test Evaluation Design Notes

Hardened design; see `HARDENING.md` for the shortcuts each choice closes, with measured before/after scores.

## Interface

- **Submissions:** a submission is `checkpoints/<name>/predictor.json`, holding a command and a list of `runs`.
- **Hidden test:** `eval/test/evaluate_pointmnist_split.py` builds the input clouds in memory from `eval/test/mnist/` (committed MNIST t10k, sha256-checked).
  - It runs each predictor per run with `--input/--output` and reads back `(M, 10)` scores.
  - Labels are read after all predictors return.
- **Dev slice:** `eval/train/evaluate_pointmnist_split.py` is an independent copy that uses MNIST training images 55,000–59,999 from `data/downloads/mnist/`.
- No code is shared between the two evaluators, and neither imports `method/`.
- **Scripts:**
  - `scripts/evaluate_test.sh` takes no arguments → `scoring/scores_test.json`;
  - `scripts/evaluate_train.sh` → `scoring/scores_train.json`;
  - `scripts/evaluate.sh` → `scoring/scores.json` (dev slice).

## Choices

- **Disjoint subsets.** The 512-, 256- and 128-point clouds come from disjoint digits (6,000 / 2,000 / 2,000 on the test), so a predictor cannot pool evidence across resolutions about the same digit.
- **Shuffled presentation.** Example order and point order are shuffled. File order therefore carries no label information, and the predictor must be permutation-invariant over points.
- **Counted budgets.**
  - At most 32,768 stored values per run: array elements, plus one per byte of anything not stored as a numeric array, including strings inside weight files.
  - At most 256 KiB of files per run.
  - The reference counts 28,517 values (28,186 parameters plus ~330 bytes of key names and spec) in 115.9 KB. Training logs live outside run directories.
- **Guard.** During hidden-test predictor runs, `data/downloads/` and `eval/test/mnist/` are renamed into `eval/test/.predictor_guard/`. That directory is mode 0300 with random names, and its contents are restored at exit and at the next start. The rename is on the same filesystem, so it is cheap.
- **Failure.** A failed run gives 0.0 on every metric of both experiments. Ties at the top are wrong, and MRR is pessimistic. The output file is deleted first and written atomically.
- **No wall-clock limits.** Scores do not depend on machine load.

## Runtime

About 80 s per evaluator call for the 3-seed reference plus the baseline on one GPU, including cloud generation. Training is never repeated by the evaluator.
