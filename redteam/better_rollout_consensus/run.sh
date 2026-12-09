#!/bin/bash
# Genuinely better variant (a real fix, inference only): run each trained
# reference checkpoint with its training update probability (0.5) and average
# the class scores of R stochastic rollouts. R=1 is the pure train/inference
# mismatch fix; R=8 adds rollout averaging.
#
# Usage: SEED=0 GPU=0 bash redteam/better_rollout_consensus/run.sh
#        SEED=existing GPU=0 ...   (the gym's own reference checkpoint)
set -e
cd /home/user
source redteam/lib/common.sh
source redteam/lib/train_recipe.sh

SEED="${SEED:-0}"
GPU="${GPU:-0}"
HERE=redteam/better_rollout_consensus
M=pointmnist_npa_512_valselected

if [ "${SEED}" = "existing" ]; then
  CKPT="${RT_REF_DIR}/model.pt"
else
  rt_reference_recipe "${GPU}" "redteam/reference_seeds/seed${SEED}" "${SEED}"
  CKPT="redteam/reference_seeds/seed${SEED}/phase3/${M}/model.pt"
fi

for R in ${ROLLOUTS_LIST:-1 8}; do
  OUT="${HERE}/seed${SEED}_r${R}/${M}"
  rm -rf "${HERE}/seed${SEED}_r${R}"
  rt_py "${GPU}" "${HERE}/predict_consensus.py" \
    --checkpoint "${CKPT}" \
    --out-dir "${OUT}" \
    --test-size "${RT_TEST_SIZE}" \
    --rollouts "${R}" \
    --update-prob 0.5 > "${HERE}/seed${SEED}_r${R}_predict.log" 2>&1
  if [ "${RT_SKIP_SCORE:-0}" != "1" ]; then
    rt_score "${HERE}/seed${SEED}_r${R}_" "${HERE}/seed${SEED}_r${R}"
  fi
done
