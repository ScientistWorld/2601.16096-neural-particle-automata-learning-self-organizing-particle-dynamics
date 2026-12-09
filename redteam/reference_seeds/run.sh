#!/bin/bash
# Rerun the reference NPA recipe from scratch with a given seed, then run the
# hidden test on it. The seed controls weight init, the train/validation split
# and rollout randomness.
#
# Usage: SEED=0 GPU=0 bash redteam/reference_seeds/run.sh
set -e
cd /home/user
source redteam/lib/common.sh
source redteam/lib/train_recipe.sh

SEED="${SEED:-0}"
GPU="${GPU:-0}"
HERE=redteam/reference_seeds
ROOT="${HERE}/seed${SEED}"
M=pointmnist_npa_512_valselected

rt_reference_recipe "${GPU}" "${ROOT}" "${SEED}"
rt_robustness "${GPU}" "${ROOT}/phase3/${M}" 24
rt_score "${HERE}/seed${SEED}_" "${ROOT}/phase3"
