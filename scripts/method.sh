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
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
POOL_SIZE="${POOL_SIZE:-1024}"
RESET_PROB="${RESET_PROB:-0.1}"
OVERFLOW_WEIGHT="${OVERFLOW_WEIGHT:-0.001}"
VALIDATION_SIZE="${VALIDATION_SIZE:-1000}"
OUT_DIR="${OUT_DIR:-checkpoints/pointmnist_npa}"
SCORE_OUT="${SCORE_OUT:-scoring/scores.json}"
BASELINE_OUT_DIR="${BASELINE_OUT_DIR:-}"
RUN_ROBUSTNESS="${RUN_ROBUSTNESS:-1}"
UPDATE_PROBS="${UPDATE_PROBS:-1.0,0.5,0.25}"
RESUME="${RESUME:-}"
EPOCH_OFFSET="${EPOCH_OFFSET:-0}"
RESUME_ARGS=()
if [ -n "${RESUME}" ]; then
  RESUME_ARGS=(--resume "${RESUME}")
fi
ROBUSTNESS_ARGS=()
BASELINE_ARGS=(--baseline-metrics "" --baseline-predictions "")
if [ -n "${BASELINE_OUT_DIR}" ]; then
  BASELINE_ARGS=(
    --baseline-metrics "${BASELINE_OUT_DIR}/metrics.json"
    --baseline-predictions "${BASELINE_OUT_DIR}/predictions.npz"
  )
fi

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
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --pool-size "${POOL_SIZE}" \
  --reset-prob "${RESET_PROB}" \
  --overflow-weight "${OVERFLOW_WEIGHT}" \
  --validation-size "${VALIDATION_SIZE}" \
  --epoch-offset "${EPOCH_OFFSET}" \
  --out-dir "${OUT_DIR}" \
  "${RESUME_ARGS[@]}"

if [ "${RUN_ROBUSTNESS}" != "0" ]; then
  python method/evaluate_checkpoint.py \
    --checkpoint "${OUT_DIR}/model.pt" \
    --out-dir "${OUT_DIR}" \
    --n-points "${N_POINTS}" \
    --test-size "${TEST_SIZE}" \
    --batch-size "${BATCH_SIZE}" \
    --steps 24 \
    --update-probs "${UPDATE_PROBS}"
  ROBUSTNESS_ARGS=(--npa-robustness "${OUT_DIR}/robustness_update_prob.npz")
elif [ -f "${OUT_DIR}/robustness_update_prob.npz" ]; then
  ROBUSTNESS_ARGS=(--npa-robustness "${OUT_DIR}/robustness_update_prob.npz")
fi

bash scripts/evaluate.sh \
  --n-points "${N_POINTS}" \
  --test-size "${TEST_SIZE}" \
  --npa-metrics "${OUT_DIR}/metrics.json" \
  --npa-predictions "${OUT_DIR}/predictions.npz" \
  "${ROBUSTNESS_ARGS[@]}" \
  "${BASELINE_ARGS[@]}" \
  --out "${SCORE_OUT}"
