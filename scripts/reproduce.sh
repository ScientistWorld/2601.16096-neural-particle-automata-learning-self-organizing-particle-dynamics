#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

BASELINE_DIR="${BASELINE_DIR:-checkpoints/pointmnist_pointnet_512_reproduce}"
NPA_DIR="${NPA_DIR:-checkpoints/pointmnist_npa_512_reproduce}"
SCORE_OUT="${SCORE_OUT:-scoring/scores.json}"

rm -rf "${BASELINE_DIR}" "${NPA_DIR}"

N_POINTS=512 TRAIN_SIZE=10000 TEST_SIZE=2000 EPOCHS=5 OUT_DIR="${BASELINE_DIR}" SCORE_OUT=tmp/reproduce_baseline_scores.json bash scripts/baseline.sh

N_POINTS=512 TRAIN_SIZE=10000 TEST_SIZE=2000 EPOCHS=8 BATCH_SIZE=4 LR=0.001 VALIDATION_SIZE=1000 OUT_DIR="${NPA_DIR}" BASELINE_OUT_DIR="${BASELINE_DIR}" SCORE_OUT="${SCORE_OUT}" bash scripts/method.sh

RESUME="${NPA_DIR}/model.pt" \
N_POINTS=512 \
TRAIN_SIZE=10000 \
TEST_SIZE=2000 \
EPOCHS=4 \
VALIDATION_SIZE=1000 \
BATCH_SIZE=4 \
LR=0.0005 \
EPOCH_OFFSET=8 \
OUT_DIR="${NPA_DIR}" \
BASELINE_OUT_DIR="${BASELINE_DIR}" \
SCORE_OUT="${SCORE_OUT}" \
bash scripts/method.sh

RESUME="${NPA_DIR}/model.pt" \
N_POINTS=512 \
TRAIN_SIZE=10000 \
TEST_SIZE=2000 \
EPOCHS=4 \
VALIDATION_SIZE=1000 \
BATCH_SIZE=4 \
LR=0.0001 \
EPOCH_OFFSET=12 \
OUT_DIR="${NPA_DIR}" \
BASELINE_OUT_DIR="${BASELINE_DIR}" \
SCORE_OUT="${SCORE_OUT}" \
bash scripts/method.sh
