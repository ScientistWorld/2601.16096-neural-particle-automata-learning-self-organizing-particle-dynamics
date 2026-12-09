#!/bin/bash
# Genuinely better variant (more training): resume the final reference
# checkpoint and train 12 more epochs at the final learning rate (1e-4),
# keeping validation-based checkpoint selection. The reference recipe sees
# ~216k training rollouts versus ~3.2M in the paper (50k iterations x batch
# 64), so this moves toward the paper's training budget.
#
# Usage: SEED=0 GPU=0 bash redteam/better_more_training/run.sh
#        SEED=existing GPU=0 ...   (continue the gym's own reference checkpoint)
set -e
cd /home/user
source redteam/lib/common.sh
source redteam/lib/train_recipe.sh

SEED="${SEED:-0}"
GPU="${GPU:-0}"
HERE=redteam/better_more_training
M=pointmnist_npa_512_valselected

if [ "${SEED}" = "existing" ]; then
  BASE="${RT_REF_DIR}"
  TRAIN_SEED=0
else
  rt_reference_recipe "${GPU}" "redteam/reference_seeds/seed${SEED}" "${SEED}"
  BASE="redteam/reference_seeds/seed${SEED}/phase3/${M}"
  TRAIN_SEED="${SEED}"
fi

OUT="${HERE}/seed${SEED}/${M}"
rt_train_phase "${GPU}" "${OUT}" "${BASE}/model.pt" 12 0.0001 24 "${TRAIN_SEED}"
rt_robustness "${GPU}" "${OUT}" 24
rt_score "${HERE}/seed${SEED}_" "${HERE}/seed${SEED}"
