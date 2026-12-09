#!/bin/bash
# Training helpers that reproduce the gym's reference NPA recipe exactly as it
# was used to build checkpoints/pointmnist_npa_512_valselected (see git
# history of scripts/run.sh at e043343, d366d98, 0e98246):
#   phase 1: 12 epochs, lr 1e-3        (train_pointmnist.py fresh)
#   phase 2:  6 epochs, lr 5e-4        (--resume phase 1, --epoch-offset 12)
#   phase 3:  6 epochs, lr 1e-4        (--resume phase 2, --epoch-offset 18)
# with batch 4, rollout [12, 24], eval steps 24, pool 1024, reset 0.25,
# 10,000 train examples of which 1,000 are a validation split, 2,000 test.
# Source after redteam/lib/common.sh.

RT_TEST_SIZE="${RT_TEST_SIZE:-2000}"

# rt_train_phase <gpu> <out_method_dir> <resume_model_or_empty> <epochs> <lr> <epoch_offset> <seed> [extra train args]
rt_train_phase() {
  local gpu="$1" out="$2" resume="$3" epochs="$4" lr="$5" offset="$6" seed="$7"
  shift 7
  if [ -f "${out}/.done" ]; then
    echo "[rt] skip finished phase ${out}"
    return 0
  fi
  rm -rf "${out}"
  mkdir -p "${out}"
  local resume_args=()
  if [ -n "${resume}" ]; then
    # Copy the previous phase's model so the phase directory always holds a
    # loadable model.pt even if no epoch improves validation accuracy.
    cp "${resume}" "${out}/model.pt"
    resume_args=(--resume "${out}/model.pt")
  fi
  echo "[rt] $(date -u +%H:%M:%S) train ${out} epochs=${epochs} lr=${lr} seed=${seed} extra=$*"
  rt_py "${gpu}" "${RT_WS}/method/train_pointmnist.py" \
    --n-points 512 \
    --train-size 10000 \
    --test-size "${RT_TEST_SIZE}" \
    --epochs "${epochs}" \
    --batch-size 4 \
    --steps-min 12 \
    --steps-max 24 \
    --eval-steps 24 \
    --pool-size 1024 \
    --reset-prob 0.25 \
    --validation-size 1000 \
    --lr "${lr}" \
    --epoch-offset "${offset}" \
    --seed "${seed}" \
    --out-dir "${out}" \
    "${resume_args[@]}" \
    "$@" > "${out}/train.log" 2>&1
  touch "${out}/.done"
  echo "[rt] $(date -u +%H:%M:%S) done ${out}"
}

# rt_robustness <gpu> <method_dir> [steps]
# Same call as scripts/method.sh: rewrites predictions.npz (update prob 1.0)
# and writes robustness_update_prob.npz for update probabilities 1.0/0.5/0.25.
rt_robustness() {
  local gpu="$1" dir="$2" steps="${3:-24}"
  if [ -f "${dir}/.robust_done" ]; then
    return 0
  fi
  rt_py "${gpu}" "${RT_WS}/method/evaluate_checkpoint.py" \
    --checkpoint "${dir}/model.pt" \
    --out-dir "${dir}" \
    --n-points 512 \
    --test-size "${RT_TEST_SIZE}" \
    --batch-size 8 \
    --steps "${steps}" \
    --update-probs 1.0,0.5,0.25 > "${dir}/robustness.log" 2>&1
  touch "${dir}/.robust_done"
}

# rt_reference_recipe <gpu> <root> <seed> [extra train args applied to every phase]
# Produces <root>/phase{1,2,3}/pointmnist_npa_512_valselected.
rt_reference_recipe() {
  local gpu="$1" root="$2" seed="$3"
  shift 3
  local m=pointmnist_npa_512_valselected
  rt_train_phase "${gpu}" "${root}/phase1/${m}" "" "${P1_EPOCHS:-12}" 0.001 0 "${seed}" "$@"
  rt_train_phase "${gpu}" "${root}/phase2/${m}" "${root}/phase1/${m}/model.pt" "${P2_EPOCHS:-6}" 0.0005 12 "${seed}" "$@"
  rt_train_phase "${gpu}" "${root}/phase3/${m}" "${root}/phase2/${m}/model.pt" "${P3_EPOCHS:-6}" 0.0001 18 "${seed}" "$@"
}
