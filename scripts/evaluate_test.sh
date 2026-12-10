#!/bin/bash
# Hidden test: score every submission in checkpoints/ (each
# checkpoints/<name>/predictor.json) on point clouds built from the MNIST test
# split by eval/test/. Writes scoring/scores_test.json (deleted first, so a
# crash never leaves an old file behind). Takes no arguments.

set -e
cd /home/user
mkdir -p scoring
python eval/test/evaluate_pointmnist_split.py "$@"
