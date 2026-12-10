# Research Direction

## Research Problem

Can a self-organising, point-based model classify PointMNIST? Many simple local computations over an irregular point set must settle into one global digit decision. That decision must hold when the point set is made sparser.

## Core Contribution

The paper's relevant contribution is a learned particle automaton for static point-cloud classification. A future scientist should improve this mechanism: how particle states communicate, update over time and settle into a correct digit-level decision, within the paper's compact-model regime.

## Approach Scope

Stay within iterative, point-based, self-organising classifiers. You may change any of:

- the local perception operator;
- the state update rule and readout;
- the training objective, rollout schedule and curriculum (including training on several point counts);
- stabilisation, initialisation and inference-time aggregation (for example several seeded rollouts).

The evaluated system must still operate on the benchmark point cloud and use iterative point-state dynamics as its central computation.

The open gaps, measured on the hidden test:

- 512-point accuracy: 97.65% (gym reference) vs 98.42% (paper).
- Sparser clouds: 88% at 128 points.
- Worst-digit recall: 0.94.

Paired per-seed comparison against the reference is the expected way to show a gain.

## Out of Bounds

- Replacing the benchmark with image-grid MNIST classification, or rasterising the cloud into an image as the main representation.
- A conventional point-cloud, graph or transformer classifier as the main model, without iterative self-organising state dynamics.
- Ensembling with an unrelated classifier; nearest-neighbour lookup into stored training examples.
- Extra labelled data, any use of MNIST test digits, or reading anything other than the submission and source code at prediction time.
- Getting around the storage budget (bit-packing, data embedded in code or stored outside the submission).
