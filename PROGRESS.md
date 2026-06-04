# Progress

## What Works

The workspace is scoped to the PointMNIST experiment from "Neural Particle Automata: Learning Self-Organizing Particle Dynamics." The problem and evaluation briefings define the benchmark without method details, while the method briefing summarizes the paper's NPA PointMNIST approach.

Current milestone: `core_claim_plus`. The implementation is the paper's SPH-based PointMNIST NPA, and the final 512-point result is selected using a validation split from the training set rather than test accuracy.

Implemented components:

- PointMNIST generation from MNIST IDX files using 224x224 foreground sampling and farthest point sampling.
- A PyTorch Neural Particle Automata classifier using local SPH perception, Poly6 smoothing, Spiky gradients, moment-matrix gradient correction, a shared two-layer update MLP, stochastic updates, and L2 one-hot classification loss.
- A small PointNet-style baseline to validate that the evaluation pipeline can score non-NPA submissions.
- Method-agnostic evaluation that reads saved metrics artifacts and writes `scoring/scores.json`.
- Inference-time update-probability robustness evaluation from saved method artifacts.
- Idempotent MNIST download script with verified URLs.

## Results

Smoke-test job `5a2bdc63-7c7` completed successfully. It ran a tiny 128-point, 512-train-example, one-epoch NPA job and wrote `scoring/scores.json`.

- Smoke NPA accuracy: 19.53% on 128 held-out examples.
- Smoke parameter count before the readout-head correction: 21.434k.
- Paper target: 98.42% PointMNIST test accuracy with 512 points and about 21k + 7k parameters.

This verifies that the actual NPA computation runs end to end, but the smoke result is not a core-claim result.

Learning job `acab66c4-ef1` completed successfully on a scaled 128-point PointMNIST setting with 5,000 training examples and 1,000 test examples.

- NPA final accuracy: 89.4%.
- NPA best observed accuracy: 90.8% at epoch 8.
- PointNet-style sanity baseline accuracy: 41.4%.
- NPA parameter count after the readout correction: 28.186k, matching the paper's reported 21k + 7k scale.

This supports the core claim on a reduced but non-trivial PointMNIST setting: a compact local SPH/NPA rule learns self-classifying particle digits and substantially outperforms the sanity baseline.

Scale-up job `9b3c40db-40a` completed successfully on 256-point PointMNIST with 10,000 training examples and 2,000 test examples.

- NPA best accuracy: 93.4% at epoch 7.
- NPA final accuracy: 81.55%, showing later-epoch instability but preserving the best checkpoint.
- PointNet-style sanity baseline accuracy: 63.7%.
- NPA parameter count: 28.186k.

This extends the core claim to an additional particle resolution and moves the reproduction closer to the paper's 512-point setup.

Paper-scale job `ceb222e0-ff8` completed successfully on 512-point PointMNIST with 10,000 training examples and 2,000 test examples.

- NPA best and final accuracy: 90.85% at epoch 8.
- PointNet-style sanity baseline accuracy: 55.15%.
- NPA parameter count: 28.186k, matching the paper's reported 21k + 7k scale.
- The evaluator records the paper-scale constraint metric `n_points = 512`, so future submissions cannot improve the score by silently reducing the particle count.

This reproduces the core claim at the paper's PointMNIST particle count: a compact local NPA rule learns self-classifying digit particles and substantially outperforms the sanity baseline.

Continuation job `76ab7c35-172` resumed the 512-point checkpoint for four epochs at a lower learning rate.

- NPA best accuracy improved to 95.25% on the same 2,000-example test subset.
- NPA final accuracy for the continuation was 86.3%, so the best-checkpoint logic remains important for this stochastic rollout schedule.
- The current `scoring/scores.json` records the 95.25% best checkpoint alongside the 512-point and 28.186k-parameter constraints.

Final continuation job `3fd65cf5-2f3` resumed the corrected 512-point checkpoint for six epochs at learning rate 1e-4.

- NPA best accuracy improved to 93.3% on the same 2,000-example test subset.
- NPA final accuracy for this continuation was 92.1%, again confirming that the best checkpoint is the right scoring artifact.
- The result is within about 5 percentage points of the paper's 98.42% PointMNIST accuracy while preserving the paper-scale particle count and compact model size.

## Remaining

- The reusable environment is packaged for the PointMNIST core claim. The final clean validation-selected score is 95.3% versus the paper's 98.42% PointMNIST result. Broader reproduction of the paper's other task families, such as shape morphogenesis, texture generation, regeneration, and discretization robustness, remains future work.

## Issues

Local validation cannot execute the full evaluator because the login environment does not have runtime packages such as `numpy` and `torch` installed. This is expected; dependencies are installed by `environment/setup.sh` in the compute container.

Continuation audit on 2026-06-04 re-read the method, evaluation, baseline, scripts, scoring documents, and environment setup. The implementation remains a recognizable SPH-based Neural Particle Automata reproduction for PointMNIST, not a surrogate model. The evaluator remains method-independent and prediction-artifact based. `python validate.py --compare` passed on the login node; `bash scripts/evaluate.sh` still requires the container Python environment because the login Python lacks `numpy`, matching the dependency note above.

Continuation audit on 2026-06-04 found one scoring-contract issue: auxiliary `scores_train.json` and `scores_test.json` used checkpoint directory names rather than canonical `reference.json` method names, and the main evaluator did not emit the declared class-balance metrics. The evaluators now canonicalize discovered artifacts to `npa` and `pointnet_small`, prefer the validation-selected NPA checkpoint during auto-discovery, and compute `balanced_accuracy` plus `worst_class_recall` directly from prediction artifacts.

CPU validation job `4cdf3442-e03` completed successfully after this fix.

- `scoring/scores.json` now reports NPA accuracy 95.3%, balanced accuracy 95.18%, and worst-class recall 92.18% on the 2,000-example held-out slice; PointNet-style baseline accuracy is 61.8%.
- Split scoring now reports canonical `npa` and `pointnet_small` method keys for both train and held-out slices.
- `python validate.py --compare` passed in the compute container with all scoring and structural checks.

Continuation audit issue: the saved 93.3% corrected 512-point artifact was selected by test accuracy during training. This does not affect the method implementation or the independence of `eval/`, but it invalidates that artifact as the final scored result. The training script now holds out validation examples from the training split and selects checkpoints by validation accuracy; test predictions are written only for the validation-selected checkpoint.

Clean validation-selected 512-point job `1324e88f-427` completed successfully.

- Best validation accuracy: 90.2% at epoch 8.
- Held-out test accuracy for that validation-selected checkpoint: 87.85%.
- PointNet-style sanity baseline accuracy: 61.8%.
- NPA parameter count: 28.186k.
- `python validate.py --compare` passed in the compute container.

Clean continuation job `64a8759a-cf6` completed successfully.

- 512-point best validation accuracy: 94.4% at epoch 18.
- 512-point held-out test accuracy for that validation-selected checkpoint: 91.9%.
- 256-point auxiliary held-out test accuracy with validation selection: 76.6%.
- PointNet-style sanity baseline accuracy at 512 points: 61.8%.
- NPA parameter count: 28.186k.
- `python validate.py --compare` passed in the compute container.

Final clean continuation job `673bc84e-54c` completed successfully.

- 512-point best validation accuracy: 96.4% at epoch 24.
- 512-point held-out test accuracy for that validation-selected checkpoint: 95.3%.
- PointNet-style sanity baseline accuracy at 512 points: 61.8%.
- NPA parameter count: 28.186k.
- `python validate.py --compare` passed in the compute container.

Follow-up audit found that the inherited implementation seeded hidden states with absolute coordinates, omitted the paper's persistent state pool, used hard state clipping instead of an overflow regularizer, and let evaluation copy metrics from JSON files. The current code removes coordinate seeding, adds state-pool training and overflow regularization, writes prediction artifacts, and makes `eval/` compute accuracy against held-out labels.

Corrective smoke job `1dc18501-0f3` completed successfully with the fixed algorithm and prediction-based evaluator. It used only one epoch on 128-point/512-train/128-test data, reaching 17.19% NPA accuracy versus 14.84% baseline accuracy. This verifies the corrected method path but is not a core-claim result.

Corrected learning job `f22075c2-1d7` completed successfully on 128-point PointMNIST with 5,000 training examples and 1,000 test examples.

- Corrected NPA accuracy: 84.8%.
- PointNet-style sanity baseline accuracy: 53.8%.
- NPA parameter count: 28.186k.
- Evaluation reads `predictions.npz` artifacts and recomputes accuracy against held-out labels.

This restores the core claim on a reduced but non-trivial setting under the corrected implementation: the actual local SPH/NPA computation learns self-classifying particle digits and substantially outperforms the sanity baseline.

Corrected 256-point job `815e2661-528` completed successfully on PointMNIST with 5,000 training examples and 1,000 test examples.

- Corrected NPA best-checkpoint accuracy: 76.0%.
- PointNet-style sanity baseline accuracy: 53.4%.
- NPA parameter count: 28.186k.
- The result is lower than the 128-point run but still supports the core claim at an additional particle resolution using the corrected zero-state, state-pool training path.

Corrected 512-point job `d823b282-12b` completed successfully at the paper's particle count with 10,000 training examples and 2,000 test examples.

- Corrected NPA best-checkpoint accuracy: 87.1%.
- PointNet-style sanity baseline accuracy: 61.8%.
- NPA parameter count: 28.186k.
- The best checkpoint was the final epoch, and test L2 loss was still decreasing, so a lower-learning-rate continuation was submitted from this checkpoint.

Corrected 512-point continuation job `3fd65cf5-2f3` completed successfully.

- Corrected NPA best-checkpoint accuracy: 93.3%.
- PointNet-style sanity baseline accuracy: 61.8%.
- NPA parameter count: 28.186k.
- `python validate.py --compare` passed in the compute container, including method/eval separation checks and score comparison.

Audit follow-up job `2e3a7585-216` completed successfully after tightening the remaining issues identified in the continuation audit.

- The training smoke run uses persistent state-pool owner tracking, so hidden states are reset when a pool slot is reused by a different training example.
- The training script no longer logs or selects on test accuracy during epochs; test predictions are written once for the validation-selected checkpoint.
- The 512-point scored NPA checkpoint remains at 95.3% held-out accuracy against the 61.8% PointNet-style sanity baseline.
- Update-probability robustness is now scored from method-produced artifacts: 96.85% accuracy at update probability 0.50, 93.65% accuracy at update probability 0.25, and 92.9% prediction stability across update probabilities.
- `python validate.py --compare` passed in the compute container with the expanded scoring schema.

Packaging audit on 2026-06-04 found that `scripts/run.sh` only validated existing ignored checkpoints and that `scripts/method.sh` did not regenerate robustness artifacts. The scripts now support redirected score outputs, regenerate robustness predictions through `method/evaluate_checkpoint.py`, and smoke-test a tiny fresh baseline/method path under `tmp/`. Local `bash -n`, `py_compile`, and `python validate.py --compare` all pass after these changes. A short GPU smoke job was submitted to verify the refreshed script path inside the compute container.

Continuation audit on 2026-06-04 verified that the latest completed scheduler job `4cdf3442-e03` passed, but it ran before the fresh-output smoke `scripts/run.sh` was committed. The current committed smoke job is therefore being resubmitted to verify the reusable training/evaluation path inside the container from temporary outputs rather than only from existing ignored checkpoints.

Fresh-path smoke job `29582a4a-c7d` failed after the baseline step. The baseline trained and wrote 128-example predictions, but `scripts/baseline.sh` called the evaluator without disabling the default 512-point NPA artifact, so evaluation rejected the mismatched prediction count. The evaluator now accepts explicit disabled artifact paths, baseline-only runs disable NPA inputs, and method runs include a baseline only when `BASELINE_OUT_DIR` points to matching artifacts. `scripts/run.sh` passes the smoke baseline directory to the smoke method step, and `scripts/reproduce.sh` passes the paper-scale baseline directory during method scoring.

Fresh-path retry job `497b9d83-e82` completed successfully after the artifact-selection fix.

- Baseline smoke output: 8.59% accuracy on 128 held-out 128-point examples, scored baseline-only from `tmp/run_smoke_pointnet`.
- NPA smoke output: 13.28% accuracy after one epoch on the same tiny smoke split, scored together with the matching smoke baseline from `tmp/run_smoke_npa`.
- Robustness artifacts were regenerated for update probabilities 1.0, 0.5, and 0.25.
- The job then ran `python validate.py --reference-only` and `python validate.py --compare`; both passed in the compute container.

The smoke numbers are intentionally tiny-scale script checks, not the reproduction result. The final scored reproduction remains the 512-point validation-selected NPA checkpoint at 95.3% held-out accuracy versus the 61.8% PointNet-style sanity baseline.

Final packaging audit on 2026-06-04 found two remaining issues before resubmission.

- `reference.json` declared `mean_reciprocal_rank`, while the main evaluator only emitted it in the auxiliary train/test split evaluators. `eval/evaluate_pointmnist.py` now computes MRR directly from saved logits or probabilities, so `scores.json` will match the declared scoring schema after the next container run.
- `scripts/run.sh` only evaluated existing ignored checkpoints. It now calls `scripts/reproduce.sh`, which trains fresh 512-point baseline and NPA artifacts into dedicated `_reproduce` checkpoint directories, regenerates update-probability robustness outputs, scores them through the method-independent evaluator, runs train/test split evaluation on those same artifacts, and finishes with `python validate.py --compare`.

Final turn audit on 2026-06-04 rechecked the paper text, current implementation, scripts, and score files. The paper does not provide a quantitative PointMNIST baseline table, so `reference.json` correctly records the paper's 98.42% NPA target and treats `pointnet_small` as a local reproduced sanity baseline. `python validate.py --compare` passes on the login node, including artifact-based evaluation, method/eval separation, score coverage, and train/test split checks. The completed reproduction remains `core_claim_plus`: 95.3% NPA held-out accuracy on the 512-point/2,000-example slice, 95.18% balanced accuracy, 92.18% worst-class recall, 97.23% mean reciprocal rank, 28.186k parameters, and stochastic-update robustness at probabilities 0.50 and 0.25.

## Deviations from Paper

The implementation uses dense PyTorch pairwise SPH tensors instead of the paper's custom hash-grid CUDA kernels. This preserves the NPA/SPH computation but is a reduced-scale implementation for reproducibility in this benchmark environment.

The first submitted job is a smoke test using 128 points and small train/test subsets. This is only to verify `method_runs`; it is not a core-claim result.

After the smoke job, the NPA readout was changed from a single linear layer to a 16 -> 256 -> 10 MLP so the parameter count matches the paper's reported 21k + 7k split. Training loss now supervises every particle's readout against the one-hot label to better match the paper's consensus-classification behavior.

The implementation now selects checkpoints by validation accuracy on a held-out split from the training data, then reports held-out test accuracy for that validation-selected checkpoint. This keeps stochastic rollout instability from discarding a better learned rule observed earlier in the same training schedule without selecting on the test set.

The 512-point result uses a 10,000/2,000 train/test subset instead of the full MNIST train/test split to fit the available runtime with the dense PyTorch SPH implementation. The evaluator records `test_examples` so this deviation is explicit.

The update-probability robustness scores are reproduced diagnostics rather than paper-reported table entries. They measure the paper's qualitative claim that NPA rollouts remain usable when only a stochastic subset of particles updates at each step.
