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

No reproduced scores have been generated yet. The paper reports 98.42% PointMNIST test accuracy as the target result. `scoring/reference.json` records that target plus constraint metrics for parameter count and point count.

## Remaining

- Run the scheduled smoke job to verify the container, data preparation, NPA training, and evaluation end to end.
- If the smoke job succeeds, scale to 512-point PointMNIST and tune training until the method is clearly above simple baselines.
- Add optional robustness/stability measurements after the core claim is established.

## Issues

Local validation cannot execute PyTorch because the login environment does not have `torch` installed. This is expected; dependencies are installed by `environment/setup.sh` in the compute container.

## Deviations from Paper

The implementation uses dense PyTorch pairwise SPH tensors instead of the paper's custom hash-grid CUDA kernels. This preserves the NPA/SPH computation but is a reduced-scale implementation for reproducibility in this benchmark environment.

The first submitted job is a smoke test using 128 points and small train/test subsets. This is only to verify `method_runs`; it is not a core-claim result.
