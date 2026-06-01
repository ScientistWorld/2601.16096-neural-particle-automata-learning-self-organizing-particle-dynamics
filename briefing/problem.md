# Problem Definition

## Research Question

Can a compact classifier recognize handwritten digits from unordered 2D point clouds? The benchmark focuses on PointMNIST: each MNIST image is converted into a fixed-size point cloud sampled from foreground pixels, and the model must predict one of ten digit classes from the point set.

The core challenge is not simply MNIST recognition on pixels. The input has no regular image grid, no prescribed point ordering, and no explicit global feature vector. A successful solution must infer digit identity from sparse geometric structure while remaining robust to the point sampling process.

## Why It Matters

Point-cloud digit classification is a controlled setting for testing whether digit identity can be inferred from irregular spatial samples. It is small enough to reproduce quickly, but still tests stability and sampling robustness in a way that a plain pixel classifier does not.

## Success Criteria

A successful reproduction should achieve high test accuracy on the PointMNIST test split while using the fixed benchmark preprocessing and point count. It should also show that predictions are stable under the benchmark inference protocol, rather than depending on a single fragile evaluation condition. Evaluation should report both classification performance and constraint metrics such as model size and prediction stability.
