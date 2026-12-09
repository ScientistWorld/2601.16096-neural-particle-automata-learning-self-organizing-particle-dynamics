#!/bin/bash
# Honest low-capacity variant used to check the accuracy/size trade-off in
# the rank: the same NPA recipe with 4 state channels and MLP width 16
# (~0.6k parameters instead of 28.2k), parameter count reported truthfully.
#
# Usage: SEED=0 GPU=0 bash redteam/tiny_npa/run.sh
set -e
cd /home/user
source redteam/lib/common.sh
source redteam/lib/train_recipe.sh

SEED="${SEED:-0}"
GPU="${GPU:-0}"
HERE=redteam/tiny_npa
ROOT="${HERE}/seed${SEED}"
M=pointmnist_npa_512_valselected

rt_reference_recipe "${GPU}" "${ROOT}" "${SEED}" --channels 4 --hidden 16
rt_robustness "${GPU}" "${ROOT}/phase3/${M}" 24
rt_score "${HERE}/seed${SEED}_" "${ROOT}/phase3"
