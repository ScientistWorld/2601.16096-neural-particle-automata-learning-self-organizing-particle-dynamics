#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

N_POINTS="${N_POINTS:-512}"
TRAIN_SIZE="${TRAIN_SIZE:-10000}"
TEST_SIZE="${TEST_SIZE:-2000}"
EPOCHS="${EPOCHS:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"

python data/prepare_pointmnist.py \
  --n-points "${N_POINTS}" \
  --max-train "${TRAIN_SIZE}" \
  --max-test "${TEST_SIZE}" \
  --seed 0

python method/train_pointmnist.py \
  --n-points "${N_POINTS}" \
  --train-size "${TRAIN_SIZE}" \
  --test-size "${TEST_SIZE}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --out-dir checkpoints/pointmnist_npa

bash scripts/evaluate.sh
