#!/bin/bash
# Score every submission in checkpoints/ (each checkpoints/<name>/predictor.json)
# on the visible development slice: MNIST training images 55,000-59,999,
# converted to point clouds by eval/train/. Writes scoring/scores_train.json.
# Takes no arguments; --checkpoints-dir DIR scores another directory.

set -e
cd /home/user
mkdir -p scoring
python eval/train/evaluate_pointmnist_split.py "$@"
