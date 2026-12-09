#!/bin/bash
# Clearly weaker variant (key idea removed): the same recipe, but the
# particles only get 2-3 local update steps (trained with rollouts of 2-3
# steps, evaluated after 3). With SPH radius 0.1 a particle can then only hear
# from neighbours within ~0.3 of the unit square, so the iterative local
# propagation that builds a digit-wide consensus is cut off.
#
# Usage: SEED=0 GPU=0 bash redteam/weaker_few_steps/run.sh
set -e
cd /home/user
source redteam/lib/common.sh
source redteam/lib/train_recipe.sh

SEED="${SEED:-0}"
GPU="${GPU:-0}"
HERE=redteam/weaker_few_steps
ROOT="${HERE}/seed${SEED}"
M=pointmnist_npa_512_valselected

rt_reference_recipe "${GPU}" "${ROOT}" "${SEED}" --steps-min 2 --steps-max 3 --eval-steps 3
rt_robustness "${GPU}" "${ROOT}/phase3/${M}" 3
rt_score "${HERE}/seed${SEED}_" "${ROOT}/phase3"
