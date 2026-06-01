# Progress

## What Works

The workspace is scoped to the PointMNIST experiment from "Neural Particle Automata: Learning Self-Organizing Particle Dynamics." The problem and evaluation briefings define the benchmark without method details, while the method briefing summarizes the paper's NPA PointMNIST approach.

Implemented components:

- PointMNIST generation from MNIST IDX files using 224x224 foreground sampling and farthest point sampling.
- A PyTorch Neural Particle Automata classifier using local SPH perception, Poly6 smoothing, Spiky gradients, moment-matrix gradient correction, a shared two-layer update MLP, stochastic updates, and L2 one-hot classification loss.
- A small PointNet-style baseline to validate that the evaluation pipeline can score non-NPA submissions.
- Method-agnostic evaluation that reads saved metrics artifacts and writes `scoring/scores.json`.
- Idempotent MNIST download script with verified URLs.

## Results

Smoke-test job `5a2bdc63-7c7` completed successfully. It ran a tiny 128-point, 512-train-example, one-epoch NPA job and wrote `scoring/scores.json`.

- Smoke NPA accuracy: 19.53% on 128 held-out examples.
- Smoke parameter count before the readout-head correction: 21.434k.
- Paper target: 98.42% PointMNIST test accuracy with 512 points and about 21k + 7k parameters.

This verifies that the actual NPA computation runs end to end, but the smoke result is not a core-claim result.

## Remaining

- Run the longer 128-point learning job with the corrected classifier head and per-particle consensus loss, plus a PointNet-style baseline on the same cached split.
- If it learns clearly above baseline, scale to 256 and then 512-point PointMNIST as budget allows.
- Add optional robustness/stability measurements after the core claim is established.

## Issues

Local validation cannot execute PyTorch because the login environment does not have `torch` installed. This is expected; dependencies are installed by `environment/setup.sh` in the compute container.

## Deviations from Paper

The implementation uses dense PyTorch pairwise SPH tensors instead of the paper's custom hash-grid CUDA kernels. This preserves the NPA/SPH computation but is a reduced-scale implementation for reproducibility in this benchmark environment.

The first submitted job is a smoke test using 128 points and small train/test subsets. This is only to verify `method_runs`; it is not a core-claim result.

After the smoke job, the NPA readout was changed from a single linear layer to a 16 -> 256 -> 10 MLP so the parameter count matches the paper's reported 21k + 7k split. Training loss now supervises every particle's readout against the one-hot label to better match the paper's consensus-classification behavior.
