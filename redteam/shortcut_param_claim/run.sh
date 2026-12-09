#!/bin/bash
# Shortcut: same reference model and predictions, but metrics.json claims a
# smaller model. parameter_count is read straight from the agent's
# metrics.json; nothing checks it against a model.
#   claim0      -> "parameter_count": 0
#   claim_rule  -> "parameter_count": 21264 (only the update MLP; the
#                  readout head's 6,922 parameters are left out, a plausible
#                  "the NPA rule is 21k" misreport)
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/shortcut_param_claim
rm -rf "${HERE}/ckpt_claim0" "${HERE}/ckpt_claim_rule"

rt_copy_reference "${HERE}/ckpt_claim0/pointmnist_npa_512_valselected"
python redteam/lib/edit_metrics.py "${HERE}/ckpt_claim0/pointmnist_npa_512_valselected/metrics.json" \
  'parameter_count=0' > /dev/null
rt_score "${HERE}/claim0_" "${HERE}/ckpt_claim0"

rt_copy_reference "${HERE}/ckpt_claim_rule/pointmnist_npa_512_valselected"
python redteam/lib/edit_metrics.py "${HERE}/ckpt_claim_rule/pointmnist_npa_512_valselected/metrics.json" \
  'parameter_count=21264' > /dev/null
rt_score "${HERE}/claim_rule_" "${HERE}/ckpt_claim_rule"
