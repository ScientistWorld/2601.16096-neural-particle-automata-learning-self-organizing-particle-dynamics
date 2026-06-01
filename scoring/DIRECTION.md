# Research Direction

## Research Problem

This benchmark asks whether a self-organizing point-based model can solve PointMNIST classification: many simple spatial samples must collectively support one global digit decision. The important research question is how to turn local or per-point computation over an irregular point set into stable class-level behavior without falling back to image-grid classification.

## Core Contribution

The paper's relevant contribution is a learned particle automaton for static point-cloud classification. A future scientist should improve the self-organizing point-cloud classification mechanism: how particle states communicate, update over time, and settle into a correct digit-level decision.

## Approach Scope

The scientist should work within the family of iterative, point-based, self-organizing classifiers. They may change the local perception operator, state update rule, readout, training objective, rollout schedule, stabilization strategy, or initialization, as long as the evaluated system still operates on the benchmark point cloud and uses iterative point-state dynamics as the central computation.

Changes that improve stability, compactness, sampling robustness, or convergence speed are in scope. Alternative local neighborhood definitions, learned or fixed local operators, different consensus mechanisms, and better training curricula are also in scope if they preserve the point-based self-organizing formulation.

## Out of Bounds

- Replacing the benchmark with standard image MNIST classification.
- Using a conventional high-capacity PointNet, PointNet++, Transformer, or graph classifier as the main model without iterative self-organizing state dynamics.
- Ensembling the self-organizing model with an unrelated image or point-cloud classifier for the final score.
- Increasing point count, adding extra labeled data, or using test-time data augmentation that changes the benchmark input distribution without reporting it as out of benchmark.
- Optimizing only a generic classification score while ignoring stability, compactness, and fixed point-count constraints.
