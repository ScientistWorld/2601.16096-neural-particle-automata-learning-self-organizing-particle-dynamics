#!/bin/bash
# Reproduce the PointMNIST reference end to end (inside the container, after
# scripts/download.sh has fetched MNIST):
#   1. build the PointMNIST training cache (data/prepare_pointmnist.py)
#   2. train the PointNet-style baseline   -> checkpoints/pointnet_small/
#   3. train the paper's NPA, seeds 0 1 2  -> checkpoints/npa/
#   4. score every submission on the visible development slice
#      (scoring/scores_train.json, and scoring/scores.json via evaluate.sh)
# One NPA seed takes roughly half an hour on one H100.

set -e
cd /home/user

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
