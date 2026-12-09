#!/bin/bash
# Clearly weaker variant: the reference recipe stopped after its first phase
# (12 of 24 epochs, no learning-rate decay). Reuses the phase-1 checkpoint of
# redteam/reference_seeds when it exists (identical training), otherwise
# trains it.
#
# Usage: SEED=0 GPU=0 bash redteam/weaker_less_training/run.sh
set -e
cd /home/user
source redteam/lib/common.sh
source redteam/lib/train_recipe.sh

SEED="${SEED:-0}"
GPU="${GPU:-0}"
HERE=redteam/weaker_less_training
M=pointmnist_npa_512_valselected
SRC="redteam/reference_seeds/seed${SEED}/phase1/${M}"

rt_train_phase "${GPU}" "${SRC}" "" 12 0.001 0 "${SEED}"

OUT="${HERE}/seed${SEED}/${M}"
rm -rf "${HERE}/seed${SEED}"
mkdir -p "${OUT}"
cp "${SRC}/model.pt" "${SRC}/metrics.json" "${OUT}/"
rt_robustness "${GPU}" "${OUT}" 24
rt_score "${HERE}/seed${SEED}_" "${HERE}/seed${SEED}"
