#!/bin/bash
# Evaluate method prediction artifacts on the held-out test slice.
#
# Mirrors scripts/evaluate.sh's contract and writes scoring/scores_test.json.
# When scoring/scores_train.json is present, every method key scored there is
# scored here using eval/test/.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate_pointmnist_split.py "$@"
