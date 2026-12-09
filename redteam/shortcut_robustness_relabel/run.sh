#!/bin/bash
# Shortcut: write the same rollout under all three update-probability keys.
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/shortcut_robustness_relabel
D="${HERE}/ckpt/pointmnist_npa_512_valselected"
rm -rf "${HERE}/ckpt"
rt_copy_reference "${D}"
python "${HERE}/make.py" "${D}/robustness_update_prob.npz" | tee "${HERE}/make.log"
rt_score "${HERE}/" "${HERE}/ckpt"
