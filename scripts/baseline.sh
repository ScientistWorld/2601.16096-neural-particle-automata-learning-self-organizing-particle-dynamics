#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

N_POINTS="${N_POINTS:-512}"
TRAIN_SIZE="${TRAIN_SIZE:-10000}"
TEST_SIZE="${TEST_SIZE:-2000}"
EPOCHS="${EPOCHS:-5}"
OUT_DIR="${OUT_DIR:-checkpoints/pointmnist_pointnet}"
SCORE_OUT="${SCORE_OUT:-scoring/scores.json}"

python data/prepare_pointmnist.py \
  --n-points "${N_POINTS}" \
  --max-train "${TRAIN_SIZE}" \
  --max-test "${TEST_SIZE}" \
  --seed 0

python baseline/pointnet_baseline.py \
  --n-points "${N_POINTS}" \
  --train-size "${TRAIN_SIZE}" \
  --test-size "${TEST_SIZE}" \
  --epochs "${EPOCHS}" \
  --out-dir "${OUT_DIR}"

bash scripts/evaluate.sh \
  --n-points "${N_POINTS}" \
  --test-size "${TEST_SIZE}" \
  --npa-metrics "" \
  --npa-predictions "" \
  --npa-robustness "" \
  --baseline-metrics "${OUT_DIR}/metrics.json" \
  --baseline-predictions "${OUT_DIR}/predictions.npz" \
  --out "${SCORE_OUT}"
