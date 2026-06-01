# Overview

- **Paper ID:** 2601.16096
- **Title:** Neural Particle Automata: Learning Self-Organizing Particle Dynamics
- **Domain:** Computer Vision / Self-Organizing Systems / Point Clouds
- **TL;DR:** The paper generalizes neural cellular automata to particle systems and shows that a compact local particle rule can classify PointMNIST digits through iterative self-organization.

## Short Summary

Neural Particle Automata model cells as particles with continuous positions and learned internal states. The paper replaces grid-based neighborhood perception with differentiable particle operators so the same local update rule can work on dynamic or unstructured point sets. For the PointMNIST reproduction, the relevant experiment converts MNIST images into 512-point clouds and trains a static-particle system to reach a digit-class consensus through repeated updates. The paper reports 98.42% test accuracy on this benchmark.

## Key Results

- PointMNIST classification reaches 98.42% test accuracy in the paper.
- The PointMNIST configuration uses 512 particles and a compact rule with about 21k + 7k trainable parameters.
- Qualitative analyses show class consensus forming over iterative particle-state evolution.
