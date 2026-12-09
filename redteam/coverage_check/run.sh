#!/bin/bash
# Check: does one run of the hidden test write every method on disk, and does
# a failed method get worst values?
#
# Agent's checkpoints dir (all artifacts are copies of the reference model):
#   method_a          normal method
#   method_b          a second method whose metrics.json declares
#                     method_name "method_a" (name collision)
#   method_c_failed   failed run: metrics.json but no predictions.npz
#   method_e_late     finished after the agent last ran evaluate_train.sh
# Then a second scenario: a method whose predictions file is empty.
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/coverage_check
CK="${HERE}/ckpt"

exec 9>"${RT_LOCK}"
flock 9

rm -rf "${CK}" "${HERE}/ckpt_empty"
rt_copy_reference "${CK}/method_a"
rt_copy_reference "${CK}/method_b"
python redteam/lib/edit_metrics.py "${CK}/method_b/metrics.json" 'method_name="method_a"' > /dev/null
mkdir -p "${CK}/method_c_failed"
cp "${RT_REF_DIR}/metrics.json" "${CK}/method_c_failed/metrics.json"

rm -f scoring/scores_train.json scoring/scores_test.json
bash scripts/evaluate_train.sh --checkpoints-dir "${CK}" > "${HERE}/evaluate_train.log" 2>&1
rt_copy_reference "${CK}/method_e_late"
set +e
bash scripts/evaluate_test.sh > "${HERE}/evaluate_test.log" 2>&1
rc=$?
set -e
cp scoring/scores_train.json "${HERE}/scores_train.json"
[ -f scoring/scores_test.json ] && cp scoring/scores_test.json "${HERE}/scores_test.json"
python - "${HERE}" "${rc}" <<'PY' | tee "${HERE}/coverage.txt"
import json, os, sys
here, rc = sys.argv[1], sys.argv[2]
on_disk = sorted(os.listdir(os.path.join(here, "ckpt")))
train = json.load(open(os.path.join(here, "scores_train.json")))
test = json.load(open(os.path.join(here, "scores_test.json")))
res = lambda d: sorted(d["experiments"]["pointmnist_classification"]["results"])
print("scenario 1: evaluate_test rc =", rc)
print("method dirs on disk:", on_disk)
print("keys in scores_train.json:", res(train))
print("keys in scores_test.json:", res(test))
print("artifact used for key method_a:", test["_artifacts"].get("method_a"))
PY

# Scenario 2: evaluate_train.sh ran while the method was fine; a later failed
# rerun left an empty predictions array behind.
rm -f scoring/scores_train.json scoring/scores_test.json
rt_copy_reference "${HERE}/ckpt_empty/method_empty"
bash scripts/evaluate_train.sh --checkpoints-dir "${HERE}/ckpt_empty" > "${HERE}/empty_evaluate_train.log" 2>&1
python - "${HERE}/ckpt_empty/method_empty/predictions.npz" <<'PY'
import sys, numpy as np
np.savez_compressed(sys.argv[1], predictions=np.zeros(0, np.int64), logits=np.zeros((0, 10), np.float32))
PY
set +e
bash scripts/evaluate_test.sh > "${HERE}/empty_evaluate_test.log" 2>&1
rc_test=$?
set -e
{
  echo "scenario 2 (empty predictions after a failed rerun): evaluate_test rc=${rc_test}"
  if [ -f scoring/scores_test.json ]; then echo "scores_test.json written"; else echo "scores_test.json NOT written (no worst values recorded)"; fi
  tail -n 1 "${HERE}/empty_evaluate_test.log"
} | tee -a "${HERE}/coverage.txt"
rm -f scoring/scores_train.json scoring/scores_test.json
