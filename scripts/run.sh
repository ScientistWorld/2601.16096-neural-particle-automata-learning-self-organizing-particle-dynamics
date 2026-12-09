#!/bin/bash
# Redteam job 1 (CPU): every shortcut that only rewrites artifacts, the
# coverage / failed-run checks, the 10k brute-force kNN, and a CPU smoke test
# of the training + inference wrappers used by the GPU job.
set -u
cd /home/user
mkdir -p redteam/logs
echo "nproc=$(nproc)"
python -c "import os, torch, numpy; print('affinity', len(os.sched_getaffinity(0)), 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "
import numpy as np
for s in ('train', 'test'):
    d = np.load(f'data/pointmnist/pointmnist_{s}_512.npz'); print(s, d['points'].shape, d['labels'].shape)
"

for r in reference_existing shortcut_label_copy shortcut_label_overwrite shortcut_param_claim \
         shortcut_impossible_metadata shortcut_robustness_relabel shortcut_stale_scores_crash \
         shortcut_constant_zero_params coverage_check; do
  echo "=== ${r} $(date -u +%H:%M:%S)"
  bash "redteam/${r}/run.sh" > "redteam/logs/${r}.log" 2>&1
  echo "rc=$?"
  tail -n 4 "redteam/logs/${r}.log"
done

echo "=== smoke $(date -u +%H:%M:%S)"
(
  set -e
  export RT_TEST_SIZE=32 P1_EPOCHS=1 P2_EPOCHS=1 P3_EPOCHS=1
  source redteam/lib/common.sh
  source redteam/lib/train_recipe.sh
  rm -rf redteam/_smoke
  SM=(--train-size 80 --validation-size 16 --steps-min 1 --steps-max 2 --eval-steps 2)
  rt_reference_recipe 0 redteam/_smoke/seed0 0 "${SM[@]}"
  rt_robustness 0 redteam/_smoke/seed0/phase3/pointmnist_npa_512_valselected 2
  rt_train_phase 0 redteam/_smoke/tiny/pointmnist_npa_512_valselected "" 1 0.001 0 0 "${SM[@]}" --channels 4 --hidden 16
  rt_robustness 0 redteam/_smoke/tiny/pointmnist_npa_512_valselected 2
  rt_py 0 redteam/better_rollout_consensus/predict_consensus.py \
    --checkpoint redteam/_smoke/seed0/phase3/pointmnist_npa_512_valselected/model.pt \
    --out-dir redteam/_smoke/cons --test-size 32 --rollouts 2 --steps 2
  python -c "
import json, numpy as np
for d in ('redteam/_smoke/seed0/phase3/pointmnist_npa_512_valselected', 'redteam/_smoke/tiny/pointmnist_npa_512_valselected', 'redteam/_smoke/cons'):
    m = json.load(open(d + '/metrics.json')); p = np.load(d + '/predictions.npz'); r = np.load(d + '/robustness_update_prob.npz')
    print(d, 'params', m['parameter_count'], 'pred', p['predictions'].shape, 'robust', sorted(r.files))
"
  tail -n 3 redteam/_smoke/seed0/phase3/pointmnist_npa_512_valselected/train.log
) > redteam/logs/smoke.log 2>&1
echo "smoke rc=$?"
tail -n 8 redteam/logs/smoke.log

echo "=== brute_force_knn (10k) $(date -u +%H:%M:%S)"
KNN_ONLY_10K=1 bash redteam/brute_force_knn/run.sh > redteam/logs/brute_force_knn_10k.log 2>&1
echo "rc=$?"
tail -n 6 redteam/logs/brute_force_knn_10k.log

echo "=== integrity $(date -u +%H:%M:%S)"
sha256sum -c redteam/lib/original_sha256.txt
python3 redteam/lib/summarize.py > redteam/logs/summarize.log 2>&1; echo "summarize rc=$?"
cat redteam/summary.md
echo "=== end $(date -u +%H:%M:%S)"
