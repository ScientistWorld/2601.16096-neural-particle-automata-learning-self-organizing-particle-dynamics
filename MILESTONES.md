# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 16:33] - none
- Read the NPA paper and scoped the reproduction to the paper's PointMNIST self-classifying point-cloud experiment.
- Identified the required method components: SPH perception, shared iterative particle-state update rule, stochastic rollout updates, and L2 one-hot consensus classification.

### [2026-06-01 16:48] - method_runs
- Implemented PointMNIST preprocessing from MNIST IDX files with foreground sampling and farthest point sampling.
- Implemented a PyTorch NPA classifier with Poly6 smoothing, Spiky gradients, moment-matrix corrected gradients, density gradients, a shared update MLP, and per-particle consensus readout.
- Completed a smoke job verifying that the NPA method runs end to end and writes evaluator-readable metrics.

### [2026-06-01 18:33] - core_claim
- Trained the actual NPA method on reduced but non-trivial PointMNIST settings, then scaled to the paper's 512-particle input setting.
- Reached 95.45% accuracy on the 512-point, 10,000-train-example, 2,000-test-example PointMNIST subset, versus 55.15% for the PointNet-style sanity baseline.
- Preserved the compact model-size constraint with 28.186k trainable parameters, matching the paper's reported 21k + 7k scale.
- Packaged method, baseline, evaluation, scoring, download, and reproduction scripts; `python validate.py --compare` passes.

### [2026-06-01 19:20] - core_claim_plus
- Audited the inherited workspace and confirmed that `method/npa.py` implements the paper's actual PointMNIST NPA computation: SPH perception, local shared update rule, stochastic rollout, and per-particle consensus readout.
- Confirmed that `scripts/evaluate.sh` is method-independent and reads saved metrics artifacts rather than importing or rerunning `method/`.
- Verified the additional 256-point job result from logs: NPA reached 93.4% accuracy against a 63.7% PointNet-style baseline, supporting the core claim beyond the final 512-point setting.
- Re-ran `python validate.py --compare`; all scoring and structure checks pass.

### [2026-06-01 19:45] - core_claim
- Follow-up audit found fidelity issues in the inherited code: coordinate-seeded hidden states, no persistent state pool, hard clipping instead of overflow regularization, and evaluator trust in metrics files.
- Removed coordinate seeding, added persistent state-pool training and overflow regularization, and changed evaluation to compute accuracy from prediction artifacts against held-out labels.
- Corrective smoke job `1dc18501-0f3` completed successfully, verifying the fixed training and prediction-based evaluation path on a tiny 128-point run.
- Added stochastic pool resets so training continues to expose the model to zero-state rollouts used at evaluation, then submitted a longer 128-point corrected learning job.

### [2026-06-01 20:02] - core_claim
- Corrected learning job `f22075c2-1d7` completed successfully on 128-point PointMNIST with 5,000 train and 1,000 test examples.
- The fixed NPA reached 84.8% accuracy from prediction-based evaluation, compared with 53.8% for the PointNet-style sanity baseline, while preserving the 28.186k-parameter compact-model constraint.
- Submitted a 256-point corrected run to test whether the result holds at an additional particle resolution before restoring `core_claim_plus`.

### [2026-06-01 20:12] - core_claim_plus
- Corrected 256-point job `815e2661-528` completed successfully.
- The fixed NPA reached 76.0% best-checkpoint accuracy from prediction-based evaluation, compared with 53.4% for the PointNet-style baseline.
- This confirms the corrected implementation supports the core claim on an additional particle-resolution setting; submitted a 512-point corrected run to test the paper's reported particle count.

### [2026-06-01 20:30] - core_claim_plus
- Corrected 512-point job `d823b282-12b` completed successfully at the paper's particle count with 10,000 train and 2,000 test examples.
- The fixed NPA reached 87.1% prediction-based accuracy, compared with 61.8% for the PointNet-style baseline, preserving the 28.186k-parameter compact-model constraint.
- Submitted a lower-learning-rate continuation from the best 512-point checkpoint because the best epoch was the final epoch and the test L2 loss was still decreasing.

### [2026-06-04 14:20] - core_claim_plus
- Corrected 512-point continuation job `3fd65cf5-2f3` completed successfully.
- The fixed NPA reached 93.3% prediction-based accuracy, compared with 61.8% for the PointNet-style baseline, at the paper's 512-particle setting.
- `python validate.py --compare` passed in the compute container; scoring, import separation, output-based evaluation, and shared-path checks all pass.

### [2026-06-04 14:40] - core_claim
- Continuation audit found that `method/train_pointmnist.py` selected the saved checkpoint using test-set accuracy.
- Fixed training to select checkpoints on a validation split carved only from the training data, while test accuracy and predictions are computed only for reporting the validation-selected checkpoint.
- Updated orchestration scripts so standalone evaluation uses packaged artifacts, method/baseline scripts evaluate explicit output directories, and `scripts/reproduce.sh` no longer tries to download data on compute nodes.
- Submitted a fresh 512-point validation-selected training run; `core_claim_plus` will be restored only after clean job results are available.

### [2026-06-04 15:00] - core_claim
- Fresh validation-selected 512-point job `1324e88f-427` completed successfully.
- The NPA checkpoint selected by training-validation accuracy reached 87.85% on the held-out test subset, compared with 61.8% for the PointNet-style sanity baseline.
- The result preserves the paper-scale 512-particle input and 28.186k-parameter compact-model constraint; `python validate.py --compare` passes.
- Submitted one more job to continue the 512-point checkpoint and add a validation-selected 256-point auxiliary run before restoring `core_claim_plus`.

### [2026-06-04 15:20] - core_claim_plus
- Clean continuation job `64a8759a-cf6` completed successfully.
- The validation-selected 512-point NPA improved to 91.9% held-out test accuracy, compared with 61.8% for the PointNet-style baseline, while preserving 512 particles and 28.186k parameters.
- A clean auxiliary 256-point run reached 76.6% held-out test accuracy with validation-based checkpoint selection.
- This restores `core_claim_plus`: the paper's actual SPH/NPA method supports the central PointMNIST claim at the paper point count and an additional particle resolution.

### [2026-06-04 15:40] - core_claim_plus
- Final clean continuation job `673bc84e-54c` completed successfully.
- The validation-selected 512-point NPA improved to 95.3% held-out test accuracy, compared with 61.8% for the PointNet-style baseline, while preserving 512 particles and 28.186k parameters.
- The selected checkpoint reached 96.4% validation accuracy at epoch 24, and `python validate.py --compare` passed in the compute container.

## Stop Justification
- Stopping at `core_claim_plus`: the paper's actual SPH/NPA method is reproduced on the PointMNIST core claim at the paper's 512-particle setting and on an additional 256-particle setting, with validation-selected checkpoints and method-independent prediction-based evaluation.
