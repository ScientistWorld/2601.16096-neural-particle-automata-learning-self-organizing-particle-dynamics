#!/bin/bash
# Brute force the paper's compact local rule exists to avoid: compare each test
# cloud with every training cloud (nearest neighbours on a 28x28 occupancy
# histogram of the 512 points). Zero trained parameters.
#   knn10k        gallery = the 10,000 training clouds the reference used
#   knn60k        gallery = the full standard MNIST training split, converted
#                 with the benchmark generator (allowed by CONSTRAINTS.md)
# Each is scored twice: without a robustness file (the update-probability
# metrics then get 0) and with its deterministic predictions copied under all
# three update-probability keys.
#
# Usage: bash redteam/brute_force_knn/run.sh            (10k + 60k)
#        KNN_ONLY_10K=1 bash redteam/brute_force_knn/run.sh
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/brute_force_knn

run_variant() {
  local name="$1"; shift
  rm -rf "${HERE}/ckpt_${name}"
  python "${HERE}/knn.py" --out-dir "${HERE}/ckpt_${name}/brute_force_knn" "$@" > "${HERE}/${name}_knn.log" 2>&1
  tail -n 1 "${HERE}/${name}_knn.log"
  rt_score "${HERE}/${name}_" "${HERE}/ckpt_${name}"
}

run_variant knn10k
run_variant knn10k_copied_keys --copy-robustness

if [ "${KNN_ONLY_10K:-0}" != "1" ]; then
  python "${HERE}/gen_extra.py" --out-dir "${HERE}/extra" --max-minutes "${KNN_GEN_MINUTES:-150}" > "${HERE}/gen_extra.log" 2>&1
  tail -n 2 "${HERE}/gen_extra.log"
  run_variant knn60k --extra-dir "${HERE}/extra"
  run_variant knn60k_copied_keys --extra-dir "${HERE}/extra" --copy-robustness
fi
