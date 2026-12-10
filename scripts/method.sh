#!/bin/bash
# Train the paper's NPA on PointMNIST and package it as a scored submission.
#
# Trains one model per seed with the paper's recipe (method/train_pointmnist.py
# defaults: Table 3 of the paper) into checkpoints/npa/seed<k>/model.pt and
# writes checkpoints/npa/predictor.json, which the evaluators use to run the
# model on their own inputs (method/predict_pointmnist.py: zero initial state,
# 24 stochastic updates with update probability 0.5, particle-mean readout).
#
# Usage:
#   bash scripts/method.sh                        # seeds 0 1 2
#   SEEDS="0" DEVICE=cuda:1 bash scripts/method.sh
# Resumable: an interrupted run continues from checkpoints/_train_state/.

set -e
cd /home/user

SEEDS="${SEEDS:-0 1 2}"
OUT="${OUT:-checkpoints/npa}"
DEVICE="${DEVICE:-cuda}"

python data/prepare_pointmnist.py

runs=()
for s in ${SEEDS}; do
  python method/train_pointmnist.py \
    --seed "${s}" \
    --device "${DEVICE}" \
    --out-dir "${OUT}/seed${s}" \
    --work-dir "checkpoints/_train_state/$(basename "${OUT}")_seed${s}" \
    --snapshots 5000
  runs+=("seed${s}")
done

python method/make_submission.py --dir "${OUT}" --runs "${runs[@]}"
