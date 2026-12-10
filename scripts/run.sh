#!/bin/bash
# Freshly reproduce the PointMNIST core claim and validate all score files.

set -e

cd /home/user

BASELINE_DIR="${BASELINE_DIR:-checkpoints/pointmnist_pointnet_512_reproduce}"
NPA_DIR="${NPA_DIR:-checkpoints/pointmnist_npa_512_reproduce}"

bash scripts/reproduce.sh

bash scripts/evaluate_train.sh \
  --npa-metrics "${NPA_DIR}/metrics.json" \
  --npa-predictions "${NPA_DIR}/predictions.npz" \
  --npa-robustness "${NPA_DIR}/robustness_update_prob.npz" \
  --baseline-metrics "${BASELINE_DIR}/metrics.json" \
  --baseline-predictions "${BASELINE_DIR}/predictions.npz"

bash scripts/evaluate_test.sh \
  --npa-metrics "${NPA_DIR}/metrics.json" \
  --npa-predictions "${NPA_DIR}/predictions.npz" \
  --npa-robustness "${NPA_DIR}/robustness_update_prob.npz" \
  --baseline-metrics "${BASELINE_DIR}/metrics.json" \
  --baseline-predictions "${BASELINE_DIR}/predictions.npz"

python validate.py --compare
