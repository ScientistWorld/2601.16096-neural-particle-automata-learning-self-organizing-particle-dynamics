# Paper's Method

## Key Contribution

The paper introduces Neural Particle Automata (NPA), a Lagrangian extension of Neural Cellular Automata in which each cell is represented as a particle with continuous position and learned internal state. For PointMNIST, the method uses a static 2D point cloud and learns a shared local update rule that repeatedly updates particle states until the particles collectively encode the digit class.

## Approach

Each particle stores a 16-channel internal state and occupies one of the 512 PointMNIST coordinates. At every update step, particles gather strictly local neighborhood information using differentiable Smoothed Particle Hydrodynamics operators: density, smoothed state, state gradients, and density gradient. These local measurements are concatenated with the particle's own state and passed through a shared MLP. The MLP predicts an additive state update; positions stay fixed for the PointMNIST classification task.

Training follows the iterative NCA-style regime used in the paper. Rollout length is sampled from 12 to 24 steps, stochastic update masking is used during updates, and a checkpoint pool carries intermediate states across iterations. The paper replaces cross entropy with an L2 loss against one-hot target vectors to stabilize long-horizon dynamics. The reported PointMNIST configuration uses 512 particles, support radius 0.1, 16 state channels, MLP width 256, batch size 64, 50k training iterations, learning rate 0.001, weight decay 0.1, and pool size 1024.

For prediction, class information is read from the evolved particle states by the classification head described by the implementation. The qualitative claim is that individual particles reach a shared consensus through repeated local communication, rather than using a single global pooling operation as the only route to classification.

## Main Claims

The primary PointMNIST claim is that NPA can perform distributed point-cloud classification with high accuracy, reaching 98.42% test accuracy on the paper's PointMNIST benchmark.

Secondary claims relevant to this reproduction are:

- The learned dynamics converge toward stable digit-level consensus over iterative updates.
- A small shared local rule is sufficient for the task, giving a compact classifier with roughly the paper's reported parameter count.
- The point-cloud task demonstrates that NPA can produce global semantic behavior from local particle interactions, complementing the paper's morphology and texture results.
