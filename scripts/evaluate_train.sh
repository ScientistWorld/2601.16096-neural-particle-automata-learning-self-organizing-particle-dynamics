#!/bin/bash
# Evaluate method prediction artifacts on the visible train slice.
#
# Mirrors scripts/evaluate.sh's contract: standalone, method-agnostic, and
# writes a scoring JSON file. Defaults enumerate scoreable checkpoint
# directories instead of assuming one fixed method name.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate_pointmnist_split.py "$@"
