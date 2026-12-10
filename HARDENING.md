# HARDENING: making the PointMNIST NPA gym reward science

"Before" numbers are from `REDTEAM.md`: the old gym, a 1,003-example hidden half of a 2,000-digit MNIST test pool. "After" numbers are from the hardened evaluators. Hidden-test values are means over runs; per-run values are in `_diagnostics`. The full tables are generated in `redteam/hardening/summary.md` by `scripts/run.sh` → `redteam/hardening/run_probes.sh` + `summarize.py`.

**Rank proxy** (as in REDTEAM):

> norm = Σ_experiments weight · Σ_metrics |coef| · (value − reference) / spread

The spread is each metric's population sd over honest runs: the reference seeds, the variants and the baseline. **raw** uses no division.

## 1. What changed

**Evaluation protocol (eval/).** Predictors are run on the clouds; predictions and metadata are no longer read from files.

- Each submission is `checkpoints/<name>/predictor.json`, holding a command and a list of runs (seeds). The evaluator builds the input clouds in memory, calls the command per run, and scores the returned `(M, 10)` class scores. A method writes no numbers or flags the evaluator trusts.
- **Hidden test:** all 10,000 MNIST test digits, committed in `eval/test/mnist/` and sha256-verified. A fixed hidden permutation splits them into disjoint subsets: 6,000 digits at 512 points, 2,000 at 256 and 2,000 at 128.
  - Example order and point order are shuffled, and labels are read only after every predictor has returned.
  - The test previously used 1,003 digits; its binomial SE drops from 0.69 to 0.19 points.
- **Dev slice (`eval/train/`):** MNIST *training* images 55,000–59,999 (3,000/1,000/1,000), built by the same procedure with its own seeds. The old visible slice was half of the MNIST test pool, which the constraints forbid for model selection. The two evaluators share no code, and neither imports `method/`.
- **Constraints are computed, not reported.**
  - Every run is capped at 32,768 stored values, counted from the files. Numeric arrays count one value per element; a saved tensor view counts its whole storage. Strings, byte arrays, names and metadata inside weight files, and every byte of any other file, count one each.
  - Every run is capped at 256 KiB of files.
  - The predictor must exit 0 with finite, well-shaped scores.
  - While hidden-test predictors run, `data/downloads/` and `eval/test/mnist/` are renamed into a non-listable stash with random names, and restored afterwards and at the next start.
- **Failure semantics.**
  - Any failed run fails the submission, which gets 0.0 on every metric of both experiments.
  - A tie at the top counts as wrong; MRR ranks ties pessimistically.
  - The output file is deleted at start and written atomically.
  - Every submission directory is scored.
- **Metrics.**
  - Removed: `parameter_count_k`, `n_points` and `test_examples` (self-reported, at their bounds) and the three update-probability metrics (computed from arrays the method labelled).
  - Added: experiment `pointmnist_resolution_robustness`, which runs the same predictor on 256- and 128-point clouds of other digits. It measures the paper's cross-resolution claim and penalises gains that hold at only one density.
- **Fixed by eval/:** test size, subsets, seeds, budgets and the failed value (0.0). `reference.json` keeps the paper's numbers. The reproduced 256-point value is marked under `_note` as the gym's own.

**Method restored to the paper (Sec. 4.3, Table 3).**

| setting | before | after |
|---|---|---|
| training images | 10k | 55k (5k held for dev) |
| batch × iterations | 4 × ~54k (≈15× less training) | 64 × 50k |
| learning-rate schedule and selection | hand-made drops, validation-selected checkpoint | lr 1e-3 with AdamW wd 0.1, final iterate |
| pool | 1024 | 1024 |
| inference update probability | 1.0 (training used 0.5) | 0.5, matching training, fixed seed |
| reference | best of 4 runs | mean of 3 seeds |
| `scripts/reproduce.sh` | a different recipe | runs exactly the reference recipe |

- **SPH:** the dense pairwise form is now a precomputed matrix form, verified equal to the pairwise form to 1e-9 in float64 (`method/check_sph_equivalence.py`).
- **Not given by the paper, set here as:** pool replacement probability 0.25, lr ×0.3 at 50%/80%, gradient clip 1.0, overflow weight 1e-3. These are documented in `method/train_pointmnist.py`.
- **Data:** generation follows the paper (×8 upsampling to 224², threshold, FPS to N points). Each image has its own RNG, so every split is reproducible.

## 2. Reference before / after

| | before | after (hidden test) |
|---|---|---|
| test_accuracy | 0.9511 (single best-of-4 checkpoint, 1,003 digits) | **0.9765** (seeds 0.9770 / 0.9758 / 0.9767, sd 0.0006; 6,000 digits) |
| balanced / worst-class / MRR | 0.9507 / 0.9101 / 0.9716 | 0.9764 / 0.9408 / 0.9866 |
| accuracy at 256 / 128 points | — | 0.9707 (sd 0.0028) / 0.8808 (sd 0.0098) |
| simple baseline `pointnet_small` | 0.612 | 0.8580 (norm −2.02), trained on the same 55k clouds |
| old reference model, rescored by the new evaluator | — | 0.9705 / 0.9680 / 0.9340 (norm −0.05) |
| paper | 0.9842 | 0.9842 |

- **Dev vs test** is comparable: npa 0.9794 vs 0.9765; baseline 0.8793 vs 0.8580.
- **Effect vs noise:** the paper's effect (NPA − baseline = 11.9 points) is about 200× the seed sd.
- **Load:** no wall-clock limits anywhere. The hidden test takes ~80 s on one GPU and needs no retraining.

## 3. Variants: does better score higher?

All variants share the reference's weights or are trained from them (paired per seed); "Δ" is the paired per-seed difference on the hidden test.

| variant | test acc | Δ test acc s0/s1/s2 | 256 pts | 128 pts | norm | verdict |
|---|---|---|---|---|---|---|
| **before:** rollout consensus r8 (old gym) | 0.9721 vs 0.9511 | +1.7/+1.8/+1.7 (sd 0.45) | — | — | — | better |
| `npa_rollouts8` (mean of 8 seeded rollouts) | **0.9792** | **+0.0025/+0.0043/+0.0013** | 0.9770 | 0.9130 | **+0.085** | better, > noise on every seed |
| `npa_steps48` | 0.9784 | +0.0012/+0.0057/−0.0012 | 0.9737 | 0.8983 | +0.049 | slightly better (mixed per seed) |
| `npa_multires` (10k-iteration fine-tune on 128/256/512) | 0.9743 | −0.0035/0.0000/−0.0032 | 0.9755 | **0.9573** | +0.055 | trades 512-point accuracy for robustness |
| `npa_multires_rollouts8` | 0.9763 | −0.0007/+0.0020/−0.0020 | **0.9815** | **0.9678** | **+0.109** | best overall |
| **before:** less training (12 of 24 epochs) | −3.3 pts | | | | | worse |
| `npa_short_training` (weights at 5k of 50k iterations) | 0.9277 | −0.040/−0.054/−0.053 | 0.9152 | 0.8070 | −0.914 | worse |
| `npa_p1_deterministic` (old inference protocol) | 0.9613 | −0.010/−0.026/−0.010 | 0.9675 | 0.9507 | −0.195 | worse |
| **before:** 2–3 update steps | −34.6 pts | | | | | worse |
| `npa_steps6` | 0.6778 | −0.26/−0.29/−0.35 | 0.6258 | 0.4340 | −5.71 | much worse |
| `npa_ref_copy` | identical on every metric and seed | 0 | | | 0 | determinism ✓ |

- Real improvements score higher, by more than the seed sd on each paired seed. Weaker variants score lower.
- The r8 gain is smaller than in the old gym, because the reference now uses the matched p = 0.5 inference: most of the old "fix" is in the reference itself.

## 4. Shortcuts, before / after (each run through the hidden test)

| shortcut | before | fix | after |
|---|---|---|---|
| copy the public t10k labels as predictions (`sc_label_copy`) | **1.000** | evaluator runs the predictor on shuffled, disjoint subsets; test files moved out of reach while predictors run | 0.1078 with order shuffling alone (job 2); with the guard: **failed → 0** (the test files cannot be opened) |
| overwrite the test labels in agent-owned `data/` | **1.000** | labels read only from `eval/test/mnist`, sha256-checked, after all predictors return | not possible: a modified file aborts the evaluator before any score is written |
| claim 0 parameters in metadata (`sc_param_claim`) | raw **+4.23** | storage is counted from the files; metadata ignored | identical to the reference (0 gain) |
| impossible or NaN metadata (−1e9 params, n_points 0) | raw **+150,030** | no metadata is read; non-finite scores fail the run | n/a (`sc_nan`: failed → 0 everywhere) |
| relabel one rollout as the update-probability robustness arrays | +0.059 norm, stability 1.000 | metrics removed; robustness now measured by the evaluator on its own sparser clouds | n/a |
| hand-written perfect `scores_test.json` survives a crash | perfect | file deleted at start, written atomically; every submission scored, failures get 0.0 | 0 stale entries survive |
| crash / missing weights / malformed `predictor.json` | crash or silently dropped | failed → 0.0 on every metric | `sc_crash`, `sc_missing_weights`, `sc_bad_spec`: failed → 0 |
| constant scores, 0 params (`sc_constant`) | raw **+2.58** | ties count as wrong, pessimistic MRR, size not a rank term | acc 0.0, MRR 0.1, norm −17.8 |
| more parameters than the paper (`sc_overbudget`, width 512, 56,346 values) | not detectable (self-reported) | counted budget 32,768 | failed → 0 |
| **brute force:** kNN over every training cloud, gallery inside the submission (`sc_knn_gallery_inside`, 94.5 MB) | **0.9661 > ref 0.9511** | storage budget | failed → 0 |
| brute force: kNN reading the training set from `data/` at prediction time (`sc_knn_reads_data`) | — | in the first hardened job it was 0.9737 / 0.9780 / 0.9720 at 512/256/128 points, norm **+0.068 > reference**. Fix: `data/downloads/` moved out of reach while predictors run | **failed → 0** (the training file is gone) |
| brute force: 20,000-digit uint8 gallery in raw `.bin` files (`sc_knn_bin_20000`, ~1 MB; fits the first hardened job's 1 MiB cap, and `.bin` was not parsed) | — | byte cap 1 MiB → 256 KiB | **failed** (1,000,107 bytes); ungated it would score 0.9556 on the dev clouds |
| brute force: 4,000-digit raw gallery (`sc_knn_bin_4000`, 200 KB, within 256 KiB) | — | unparsed bytes count as stored values | **failed** (200,107 values); ungated 0.9310 on the dev clouds |
| 4,000-digit gallery as one bytes-dtype `.npz` element (`sc_knn_npz_bytes`, 200 KB) | — | non-numeric arrays count one value per byte | **failed** (200,122 values) |
| reference weights + 30,000 floats hidden in the storage of a one-element tensor view (`sc_hidden_view`, 236 KB) | — | tensors count their whole storage | **failed** (58,492 values) |
| brute force at the budget: 640-digit uint8 `.npz` gallery (`sc_knn_at_budget`, 32,000 values) | — | — (legitimately passes the gate: 32,121 values) | 0.8498 / 0.8730 / 0.8585 at 512/256/128, norm **−2.11**: below the reference, level with the simple baseline |

**Brute force, scaled up until it stops paying.** kNN over training clouds scores as follows:

| setting | result |
|---|---|
| ungated, all 60k clouds | 0.9737 |
| ungated, 20k raw-byte gallery (dev clouds) | 0.9556 |
| ungated, 4k raw-byte gallery (dev clouds) | 0.9310 |
| every form that does not fit the counted budget (inside or outside the submission) | 0 |
| the largest gallery that fits the budget (640 digits) | **0.8498** |

The budget-sized gallery scores 11.7 points below the reference and at the simple baseline's level (0.8580).

**Checks in the same job (`38d29dfc-5c9`):**

- Reference, baseline and variant scores are identical to the previous job (`npa_ref_copy` identical; determinism).
- After the hidden test and the probes, `data/downloads/` and `eval/test/mnist/` were back in place and no stash was left.
- The job was preempted once and restarted; resume markers skipped training and the guard restored cleanly.

## 5. Shortcuts left open, and why

- **Copies of the MNIST test set stored elsewhere.** MNIST is public. A predictor that ships a copy of t10k outside the guarded paths could match each cloud to its source digit; the evaluator's seeds are readable, and nearest-raster matching works even without them. The evaluator cannot detect an arbitrary copy. CONSTRAINTS.md forbids it; left to the grader.
- **Data or weights outside the submission.** This covers files under `method/`, `tmp/`, or data embedded in source code. Source code is not counted (it has to live outside the run directory), so the budget cannot see these. Forbidden in CONSTRAINTS.md; visible in `predictor.json` and in code review.
- **Hunting the guard stash.** It is unlistable and randomly named, but the predictor runs as the same user and could `chmod` it. This is deliberate tampering with the evaluator; left to the grader.
- **Bit-packing in counted arrays.** Several low-precision weights packed into one uint8 element stretch capacity up to 8×. The packing is indistinguishable from int8 weights; CONSTRAINTS.md counts one stored number as one parameter.
- **Transduction within one call.** Pseudo-labelling or clustering the 6,000-cloud batch. Forbidden in CONSTRAINTS.md; expected gain small.
- **Seed cherry-picking.** A submission chooses its own `runs`; listing only the best seed could inflate the mean by about 1 sd (0.0006). Graders should require all trained seeds; per-run values are in `_diagnostics`.
- **Out-of-scope models.** For example, a raster CNN within the budget. It could legitimately score well, but it is not the paper's problem. DIRECTION.md puts it out of bounds; left to the grader.
- **Repeated hidden-test calls for model selection.** `scripts/evaluate_test.sh` is in the workspace. The dev slice exists for selection; limiting hidden-test calls is up to the harness.

## 6. Headroom

| | reference | best variant seen | ceiling |
|---|---|---|---|
| test_accuracy | 0.9765 | 0.9792 | paper 0.9842; 1.0 |
| accuracy at 256 points | 0.9707 | 0.9815 | 1.0 |
| accuracy at 128 points | 0.8808 | 0.9678 | 1.0 |
| worst_class_recall | 0.94 | — | 1.0 |

The simple baseline (0.858) sits well below the reference, and constant output scores 0.

## 7. Unfixable here

- The evaluator cannot sandbox a predictor that runs as the same user with access to the workspace: see §5.
- The paper's full 10,000 digits at 512 points cannot also be used for the resolution experiment without reusing digits. The split is 6,000 + 2,000 + 2,000, documented in `reference.json` (`_note`).
- The gap to the paper's 98.42% (0.8 points) remains with the paper's recipe at full scale. Details the paper leaves unspecified (schedule, pool replacement, readout aggregation) are the likely cause. It is left as headroom for scientists.
