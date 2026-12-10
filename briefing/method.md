# Paper's Method

## Key Contribution

The paper introduces Neural Particle Automata (NPA), a Lagrangian extension of Neural Cellular Automata. Each cell is a particle with a continuous position and a learned internal state. For PointMNIST, the particles are the 512 static points of a cloud. A shared local update rule is applied repeatedly until every particle's state encodes the digit class.

## Approach

**State and perception.** Each particle carries a 16-channel state, starting from zero. At every step, it perceives its neighbourhood (support radius ε = 0.1) through differentiable Smoothed Particle Hydrodynamics (SPH) operators. Neighbourhoods are strictly local.

- Kernels: Poly6 for density and smoothing, Spiky for gradients; particle mass 1/N.
- Perceived quantities:
  - the particle's own state S and the density-normalised smoothed state S~;
  - the corrected state gradient ∇S, using the moment-matrix correction with the paper's detach trick and falling back to the plain gradient when the matrix is near-singular;
  - the density gradient ∇ρ.
- Signed log-scaling (Eq. 9) compresses the perceived quantities.

**Update.** The perception vector [S, S~, ∇S, ∇ρ] (66 numbers) goes through a shared MLP, 66 → 256 → 16, whose output layer is zero-initialised. The MLP gives an additive state update. Each particle applies it with probability p = 0.5 per step (stochastic, asynchronous updates). Positions stay fixed.

**Readout.** A per-particle MLP (16 → 256 → 10) maps each state to class scores. The cloud's prediction is the mean over particles. Total: 28,186 parameters (the paper's "21k + 7k").

**Training** follows the paper's Table 3 recipe (NCA-style):

- Settings: 512 particles, batch 64, 50k iterations, AdamW with learning rate 1e-3 and weight decay 0.1, a state pool of 1024 entries, and rollout length T ~ U[12, 24].
- Loss: per-particle L2 against the one-hot digit, plus the NCA overflow regulariser.
- Pool: batches are drawn from the pool, a fraction is replaced by fresh digits with zero state, and evolved states are written back.
- Not specified by the paper, set here as: gradient clipping 1.0; overflow weight 1e-3; replacement probability 0.25; learning rate ×0.3 at 50% and 80% of training. The final iterate is kept.

**Inference in the gym reference:** 24 steps from a zero state with p = 0.5 and a fixed seed, then the particle-mean readout.

## Main Claims

- NPA performs distributed point-cloud classification with high accuracy: 98.42% on PointMNIST (paper).
- Individual particles reach a shared class consensus through repeated local communication, rather than through a global pooling layer as the only route to the decision.
- A small shared local rule suffices, giving a compact classifier.
- Local operators are what the paper credits for generalisation across particle counts. Its quantitative study of this (Sec. 4.4) is on morphogenesis. The gym's resolution experiment tests the same property on PointMNIST.

## Gym reference reproduction

Three seeds of the recipe above score 97.65% ± 0.06% on the hidden test (6,000 digits, 512 points). They score 97.07% at 256 points and 88.08% at 128 points with the unchanged model. The paper reports 98.42%. The remaining gap is discussed in `HARDENING.md` and `PROGRESS.md`.
