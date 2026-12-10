# Overview

- **Paper ID:** 2601.16096
- **Title:** Neural Particle Automata: Learning Self-Organizing Particle Dynamics
- **Domain:** Computer Vision / Self-Organizing Systems / Point Clouds
- **TL;DR:** The paper generalises neural cellular automata to particle systems. It shows that a compact local particle rule can classify PointMNIST digits through iterative self-organisation.

## Short Summary

Neural Particle Automata model cells as particles with continuous positions and learned internal states. The paper replaces grid-based neighbourhood perception with differentiable particle (SPH) operators, so the same local update rule can work on dynamic or unstructured point sets.

This gym reproduces the PointMNIST experiment: MNIST digits become 512-point clouds, and a static-particle system is trained to reach a digit-class consensus through repeated updates. The paper reports 98.42% test accuracy. The gym adds a resolution experiment: the same model on 256- and 128-point clouds.

## Key Results

- **Paper:** 98.42% PointMNIST test accuracy with about 21k + 7k trainable parameters and 512 particles.
- **Gym reference** (paper recipe, 3 seeds, hidden test):
  - 97.65% at 512 points;
  - 97.07% at 256 points and 88.08% at 128 points.
- **Simple point-set baseline:** 85.80% at 512 points.
