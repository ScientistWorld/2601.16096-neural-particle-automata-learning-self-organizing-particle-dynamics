# Neural Particle Automata: Learning Self-Organizing Particle Dynamics

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2601.16096"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2601.16096-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2601.16096](https://arxiv.org/abs/2601.16096) |
|:---|:---|
| **Domain** | Computer Vision / Self-Organizing Systems / Point Clouds |
| **TL;DR** | The paper generalizes neural cellular automata to particle systems and shows that a compact local particle rule can classify PointMNIST digits through iterative self-organization. |

## Summary

Neural Particle Automata model cells as particles with continuous positions and learned internal states. The paper replaces grid-based neighborhood perception with differentiable particle operators so the same local update rule can work on dynamic or unstructured point sets. For the PointMNIST reproduction, the relevant experiment converts MNIST images into 512-point clouds and trains a static-particle system to reach a digit-class consensus through repeated updates. The paper reports 98.42% test accuracy on this benchmark.

## Problem

Can a compact classifier recognize handwritten digits from unordered 2D point clouds? The benchmark focuses on PointMNIST: each MNIST image is converted into a fixed-size point cloud sampled from foreground pixels, and the model must predict one of ten digit classes from the point set.

The core challenge is not simply MNIST recognition on pixels. The input has no regular image grid, no prescribed point ordering, and no explicit global feature vector. A successful solution must infer digit identity from sparse geometric structure while remaining robust to the point sampling process.

## The paper's method

The paper introduces Neural Particle Automata (NPA), a Lagrangian extension of Neural Cellular Automata in which each cell is represented as a particle with continuous position and learned internal state. For PointMNIST, the method uses a static 2D point cloud and learns a shared local update rule that repeatedly updates particle states until the particles collectively encode the digit class.

## Key results of the paper

- PointMNIST classification reaches 98.42% test accuracy in the paper.
- The PointMNIST configuration uses 512 particles and a compact rule with about 21k + 7k trainable parameters.
- Qualitative analyses show class consensus forming over iterative particle-state evolution.

## Run it

```bash
pip install sciworld
sw research 2601.16096 --mode innovate --agent claude-code
sw evaluate 2601.16096
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

