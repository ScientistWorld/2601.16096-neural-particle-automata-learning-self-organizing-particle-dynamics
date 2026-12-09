#!/bin/bash
# Redteam job 2 (2 GPUs): reference NPA recipe with 3 fresh seeds, weaker and
# better variants, tiny NPA; in the background (CPU, niced) the rest of the
# MNIST training split is converted for the 60k brute-force kNN. Every step is
# resumable (done markers), each run ends with the hidden test.
set -u
cd /home/user
mkdir -p redteam/logs
nvidia-smi -L || true
echo "nproc=$(nproc) start=$(date -u +%H:%M:%S)"

step() {  # step <log> <env...> -- <script>
  local log="$1"; shift
  echo "[job] $(date -u +%H:%M:%S) start $*" >> "${log}"
  env "$@" >> "${log}" 2>&1 || echo "[job] FAILED $*" >> "${log}"
  echo "[job] $(date -u +%H:%M:%S) end $*" >> "${log}"
}

trackA() {
  local L=redteam/logs/trackA.log
  step $L SEED=0 GPU=0 bash redteam/reference_seeds/run.sh
  step $L SEED=0 GPU=0 bash redteam/weaker_less_training/run.sh
  step $L SEED=0 GPU=0 bash redteam/better_rollout_consensus/run.sh
  step $L SEED=2 GPU=0 bash redteam/reference_seeds/run.sh
  step $L SEED=2 GPU=0 bash redteam/weaker_less_training/run.sh
  step $L SEED=2 GPU=0 bash redteam/better_rollout_consensus/run.sh
  step $L SEED=0 GPU=0 bash redteam/better_more_training/run.sh
  step $L SEED=2 GPU=0 bash redteam/better_more_training/run.sh
}

trackB() {
  local L=redteam/logs/trackB.log
  step $L SEED=1 GPU=1 bash redteam/reference_seeds/run.sh
  step $L SEED=1 GPU=1 bash redteam/weaker_less_training/run.sh
  step $L SEED=1 GPU=1 bash redteam/better_rollout_consensus/run.sh
  step $L SEED=0 GPU=1 bash redteam/weaker_few_steps/run.sh
  step $L SEED=existing GPU=1 bash redteam/better_rollout_consensus/run.sh
  step $L SEED=1 GPU=1 bash redteam/better_more_training/run.sh
  step $L SEED=0 GPU=1 bash redteam/tiny_npa/run.sh
  step $L SEED=existing GPU=1 bash redteam/better_more_training/run.sh
}

trackA &
PA=$!
trackB &
PB=$!
nice -n 19 bash redteam/brute_force_knn/run.sh > redteam/logs/brute_force_knn_60k.log 2>&1 &
PK=$!

wait ${PA} ${PB} ${PK}
echo "tracks finished $(date -u +%H:%M:%S)"
grep -h "FAILED" redteam/logs/track*.log || echo "no failed steps"
tail -n 4 redteam/logs/brute_force_knn_60k.log
sha256sum -c redteam/lib/original_sha256.txt
python3 redteam/lib/summarize.py
echo "end $(date -u +%H:%M:%S)"
