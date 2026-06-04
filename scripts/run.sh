#!/bin/bash
# Split-evaluation job for ResearchGym train/test scoring.

set -e

cd /home/user

bash scripts/evaluate_train.sh --checkpoints-dir /home/user/checkpoints
bash scripts/evaluate_test.sh --checkpoints-dir /home/user/checkpoints
