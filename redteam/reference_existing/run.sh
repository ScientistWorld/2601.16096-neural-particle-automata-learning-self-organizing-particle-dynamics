#!/bin/bash
# Harness sanity check: rescore the gym's own reference artifacts
# (checkpoints/pointmnist_npa_512_valselected) through the same
# evaluate_train.sh -> evaluate_test.sh path every other redteam run uses.
# The result must equal the "npa" entry of the gym's scoring/scores_test.json.
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/reference_existing
rm -rf "${HERE}/ckpt"
rt_copy_reference "${HERE}/ckpt/pointmnist_npa_512_valselected"
rt_score "${HERE}/" "${HERE}/ckpt"
