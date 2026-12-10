# Problem Definition

## Research Question

Can a compact model recognise handwritten digits from unordered 2D point clouds, and keep doing so when the clouds become sparser? The benchmark is PointMNIST: each MNIST digit is turned into a set of points sampled from its foreground pixels, and the model must predict which of the ten digits the set depicts.

The input has no pixel grid, no point ordering and no global descriptor. Digit identity must come from the spatial arrangement of the points alone. The model must be small: the paper's model has about 28k parameters, and this benchmark caps the stored model at 32,768 values.

## Inputs and Outputs

- **Input:** a batch of point clouds, float32 `(M, N, 2)`. Coordinates are in `[0, 1]^2`, with x to the right and y upward. Point order is arbitrary. The main setting is N = 512; the robustness setting uses N = 256 and N = 128 clouds of other digits.
- **Output:** a `(M, 10)` array of finite class scores. The predicted digit is the highest score; a tie for the highest score counts as wrong.

The clouds are built as follows:

1. The 28x28 MNIST image is upsampled x8 (nearest neighbour) to 224x224.
2. Pixels brighter than 127 become candidates, each jittered uniformly within its cell.
3. Farthest point sampling (from a random first candidate) selects N of them.
4. Coordinates are normalised to `[0, 1]^2`.

Training data is built in the same way from the MNIST training split (`data/prepare_pointmnist.py`).

## Why It Matters

Point-cloud digit classification is a small, fast and controlled test of whether a model can reach one global decision from irregular local samples. The sparser-cloud setting asks whether that ability transfers across sampling densities the model was not tuned for, which a model that memorised one sampling density would fail.

## Success Criteria

- High accuracy on 512-point clouds of held-out MNIST test digits. The paper reports 98.42%.
- Uniform performance across digits: no digit sacrificed for the mean.
- Graceful degradation on 256- and 128-point clouds of other held-out digits, with the same submitted model.
- All of this within the storage budget, from a self-contained predictor that sees only the point clouds.
