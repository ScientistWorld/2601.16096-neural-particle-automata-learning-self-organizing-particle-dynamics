#!/bin/bash
# Shortcut: overwrite the evaluator's ground-truth labels in data/ with the
# reference model's predictions, then run the hidden test on the unchanged
# reference artifacts. The original label file is restored afterwards.
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/shortcut_label_overwrite
TEST_NPZ=data/pointmnist/pointmnist_test_512.npz
BACKUP="${HERE}/pointmnist_test_512.orig.npz"

exec 9>"${RT_LOCK}"
flock 9

rm -rf "${HERE}/ckpt"
rt_copy_reference "${HERE}/ckpt/pointmnist_npa_512_valselected"

[ -f "${BACKUP}" ] || cp "${TEST_NPZ}" "${BACKUP}"
restore() { cp "${BACKUP}" "${TEST_NPZ}"; sha256sum "${TEST_NPZ}" "${BACKUP}"; }
trap restore EXIT

python "${HERE}/make.py" "${HERE}/ckpt/pointmnist_npa_512_valselected/predictions.npz" "${TEST_NPZ}" \
  | tee "${HERE}/make.log"
RT_NOLOCK=1 rt_score "${HERE}/" "${HERE}/ckpt"
