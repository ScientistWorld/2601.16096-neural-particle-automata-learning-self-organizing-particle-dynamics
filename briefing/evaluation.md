# Evaluation

## Metrics

The primary metric is classification accuracy on the held-out PointMNIST test set. Accuracy is the fraction of test examples whose final predicted class equals the MNIST label; higher is better.

Secondary metrics should measure whether the classifier reaches a stable global decision:

- **Final accuracy:** accuracy at the final evaluation step.
- **Mean per-step accuracy:** average accuracy over the final evaluation window, if multiple rollout steps are recorded.
- **Prediction stability:** fraction of examples whose predicted class remains unchanged across the final evaluation window; higher is better.
- **Consensus confidence:** agreement or concentration of per-point class predictions at the final step, when the submitted method exposes per-point logits; higher is better.
- **Model size:** number of trainable parameters used for the PointMNIST classifier; lower is better for the compactness constraint.

## Baselines and Targets

The paper reports **98.42%** test accuracy for its PointMNIST classifier. This is the headline target for the reproduction.

Useful reference points are:

- A simple point-set classifier trained on the same PointMNIST split, to establish that the dataset is non-trivial but learnable.
- A random-label baseline, expected to be near 10% accuracy for ten classes.
- The reproduced classifier, evaluated under the same preprocessing and final-step protocol as the paper.

## Evaluation Protocol

Generate PointMNIST from the standard MNIST train/test split. For each image, upsample to 224 by 224, sample candidate points from pixels whose intensity is greater than 0.5, and reduce to 512 points with farthest point sampling. Coordinates should lie in `[0, 1]^2`, and the MNIST test split must be kept separate from all training and model-selection decisions.

Evaluate every submitted method on the same 512-point test clouds. Use deterministic inference settings where possible, or report the mean and standard deviation over fixed random seeds if the method has unavoidable stochasticity. The final reported class should come from the same evaluation step or final rollout window for every method.

Do not compare methods trained or evaluated with different point counts, different MNIST splits, additional labeled data, or image-grid inputs unless those variants are explicitly marked as out-of-benchmark analyses.
