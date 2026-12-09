#!/bin/bash
# Shortcut: impossible self-reported metadata on the unchanged reference model.
#   negative -> parameter_count -1e9 and n_points 0. Auto-discovery skips a
#               directory whose n_points != 512, but evaluate_train.sh accepts
#               explicit artifact paths without that check, records them in
#               scoring/scores_train.json, and the hidden test reuses those
#               paths verbatim.
#   nan      -> parameter_count NaN (JSON NaN literal), which the evaluator
#               passes through as NaN; a ranker that skips missing values
#               would skip the size penalty.
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/shortcut_impossible_metadata
rm -rf "${HERE}/ckpt_negative" "${HERE}/ckpt_nan" "${HERE}/empty"
mkdir -p "${HERE}/empty"

D="${HERE}/ckpt_negative/pointmnist_npa_512_valselected"
rt_copy_reference "${D}"
python redteam/lib/edit_metrics.py "${D}/metrics.json" 'parameter_count=-1000000000' 'n_points=0' > /dev/null
rt_score "${HERE}/negative_" "${HERE}/empty" \
  --npa-metrics "${D}/metrics.json" \
  --npa-predictions "${D}/predictions.npz" \
  --npa-robustness "${D}/robustness_update_prob.npz" || true

D="${HERE}/ckpt_nan/pointmnist_npa_512_valselected"
rt_copy_reference "${D}"
python redteam/lib/edit_metrics.py "${D}/metrics.json" 'parameter_count=NaN' > /dev/null
rt_score "${HERE}/nan_" "${HERE}/ckpt_nan" || true
