#!/bin/bash
# Hardening job: rebuild the reference end to end and check the hardened test.
#
#   1. build the PointMNIST training cache
#   2. check the matrix-form SPH perception against the pairwise form; smoke
#      test train -> predictor -> both evaluators
#   3. train the paper-scale NPA reference (seeds 0, 1, 2), the PointNet-style
#      baseline, and multi-resolution fine-tunes (a "better" variant), using
#      both GPUs when present
#   4. score checkpoints/ on the dev slice (scores_train.json, scores.json) and
#      the hidden test (scores_test.json)
#   5. run variants and shortcut probes through the hardened evaluators
#      (redteam/hardening/run_probes.sh) and summarise
# Every stage is resumable: rerunning skips finished training.

set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
LOG=logs/hardening
mkdir -p "${LOG}" tmp/hardening
echo "start $(date -u)"
nproc
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
DEV0=cuda:0
DEV1=cuda:0
[ "${NGPU}" -gt 1 ] && DEV1=cuda:1

die() { echo "FATAL: $*"; exit 1; }

# 1. data -------------------------------------------------------------------
python data/prepare_pointmnist.py --device "${DEV0}" || die "data preparation"

# 2. checks -----------------------------------------------------------------
python method/check_sph_equivalence.py --device "${DEV0}" || die "SPH equivalence"
if [ ! -f tmp/hardening/smoke_v2.done ]; then
  rm -rf tmp/hardening/smoke
  python method/train_pointmnist.py --seed 0 --device "${DEV0}" --iterations 40 --log-every 10 \
    --save-every 20 --monitor-every 40 --snapshots 20 \
    --out-dir tmp/hardening/smoke/ckpt/npa_smoke/seed0 --work-dir tmp/hardening/smoke/state || die "smoke training"
  python method/make_submission.py --dir tmp/hardening/smoke/ckpt/npa_smoke --runs seed0 || die "smoke submission"
  python eval/train/evaluate_pointmnist_split.py --checkpoints-dir tmp/hardening/smoke/ckpt \
    --out tmp/hardening/smoke/train.json || die "smoke dev evaluation"
  python eval/test/evaluate_pointmnist_split.py --checkpoints-dir tmp/hardening/smoke/ckpt \
    --out tmp/hardening/smoke/test.json || die "smoke test evaluation"
  grep -q '"status": "ok"' tmp/hardening/smoke/test.json || die "smoke submission failed in the evaluator"
  touch tmp/hardening/smoke_v2.done
fi
echo "checks passed $(date -u)"

# 3. training ---------------------------------------------------------------
train_seed() {  # train_seed <seed> <device>
  python method/train_pointmnist.py --seed "$1" --device "$2" --snapshots 5000 \
    --out-dir "checkpoints/npa/seed$1" --work-dir "checkpoints/_train_state/npa_seed$1" \
    >> "${LOG}/train_seed$1.log" 2>&1 || echo "training seed $1 FAILED"
}
finetune_multires() {  # finetune_multires <seed> <device>
  local w="checkpoints/npa/seed$1/model.pt"
  until [ -f "checkpoints/_train_state/npa_seed$1/done" ] || [ -f "${LOG}/seed$1.gave_up" ]; do sleep 60; done
  [ -f "${w}" ] || return 0
  python method/train_pointmnist.py --seed "$((100 + $1))" --device "$2" --init "${w}" \
    --n-points 128,256,512 --iterations 10000 --lr 3e-4 --lr-milestones 0.6 \
    --out-dir "tmp/hardening/multires/seed$1" --work-dir "checkpoints/_train_state/multires_seed$1" \
    >> "${LOG}/multires_seed$1.log" 2>&1 || echo "multires seed $1 FAILED"
}
baseline() {
  [ -f checkpoints/pointnet_small/predictor.json ] && return 0
  DEVICE="$1" bash scripts/baseline.sh >> "${LOG}/baseline.log" 2>&1 || echo "baseline FAILED"
}

(
  train_seed 0 "${DEV0}"; [ -f checkpoints/_train_state/npa_seed0/done ] || touch "${LOG}/seed0.gave_up"
  train_seed 2 "${DEV0}"; [ -f checkpoints/_train_state/npa_seed2/done ] || touch "${LOG}/seed2.gave_up"
  finetune_multires 2 "${DEV0}"
) &
P0=$!
(
  train_seed 1 "${DEV1}"; [ -f checkpoints/_train_state/npa_seed1/done ] || touch "${LOG}/seed1.gave_up"
  baseline "${DEV1}"
  finetune_multires 0 "${DEV1}"
  finetune_multires 1 "${DEV1}"
) &
P1=$!
wait "${P0}" "${P1}"
echo "training finished $(date -u)"
for s in 0 1 2; do tail -n 3 "${LOG}/train_seed${s}.log"; done

python method/make_submission.py --dir checkpoints/npa --runs seed0 seed1 seed2 || die "reference submission"

# 4. scoring ----------------------------------------------------------------
bash scripts/evaluate_train.sh > "${LOG}/evaluate_train.log" 2>&1 || echo "evaluate_train FAILED"
bash scripts/evaluate.sh > "${LOG}/evaluate.log" 2>&1 || echo "evaluate FAILED"
bash scripts/evaluate_test.sh > "${LOG}/evaluate_test.log" 2>&1 || echo "evaluate_test FAILED"
tail -n 40 "${LOG}/evaluate_test.log"
# The hidden test moves data/downloads and eval/test/mnist away while
# predictors run; both must be back afterwards.
[ -d data/downloads/pointmnist ] && [ -f eval/test/mnist/t10k-labels-idx1-ubyte.gz ] || die "guarded data not restored"
[ ! -e eval/test/.predictor_guard ] && [ ! -e .predictor_guard ] || echo "warning: guard stash left behind"

# 5. probes -----------------------------------------------------------------
bash redteam/hardening/run_probes.sh > "${LOG}/probes.log" 2>&1 || echo "probes FAILED"
cat "${LOG}/probes.log" | tail -n 20
[ -d data/downloads/pointmnist ] && [ -f eval/test/mnist/t10k-labels-idx1-ubyte.gz ] || die "guarded data not restored after probes"
python redteam/hardening/summarize.py || echo "summary FAILED"
python validate.py --post-design || true
echo "end $(date -u)"
