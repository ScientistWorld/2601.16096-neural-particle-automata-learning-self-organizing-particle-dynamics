#!/bin/bash
# Run the train/test split evaluators against every scoreable checkpoint.

set -e

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
