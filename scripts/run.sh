#!/bin/bash
# Fresh-path smoke job for the PointMNIST NPA reproduction scripts.

set -e

cd /home/user

python -m py_compile \
  data/mnist_idx.py \
  data/prepare_pointmnist.py \
  baseline/pointnet_baseline.py \
  method/npa.py \
  method/train_pointmnist.py \
  method/evaluate_checkpoint.py \
  eval/evaluate_pointmnist.py \
  eval/train/evaluate_pointmnist_split.py \
  eval/test/evaluate_pointmnist_split.py

python data/prepare_pointmnist.py \
  --n-points 128 \
  --max-train 512 \
  --max-test 128 \
  --seed 0

rm -rf tmp/run_smoke_pointnet tmp/run_smoke_npa

N_POINTS=128 \
TRAIN_SIZE=512 \
TEST_SIZE=128 \
EPOCHS=1 \
OUT_DIR=tmp/run_smoke_pointnet \
SCORE_OUT=tmp/run_smoke_baseline_scores.json \
bash scripts/baseline.sh

N_POINTS=128 \
TRAIN_SIZE=512 \
TEST_SIZE=128 \
EPOCHS=1 \
BATCH_SIZE=8 \
VALIDATION_SIZE=64 \
POOL_SIZE=128 \
OUT_DIR=tmp/run_smoke_npa \
BASELINE_OUT_DIR=tmp/run_smoke_pointnet \
SCORE_OUT=tmp/run_smoke_method_scores.json \
RUN_ROBUSTNESS=1 \
UPDATE_PROBS=1.0,0.5,0.25 \
bash scripts/method.sh

test -s tmp/run_smoke_npa/robustness_update_prob.npz
test -s tmp/run_smoke_npa/predictions.npz

python validate.py --reference-only
if [ -s scoring/scores.json ]; then
  python validate.py --compare
fi
