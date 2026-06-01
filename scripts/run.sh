#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

python - <<'PY'
import torch
from method.npa import NPAClassifier
m = NPAClassifier(channels=8, hidden=32, eps=0.2)
x = torch.rand(2, 32, 2)
y = m(x, steps=2)
print("npa_smoke_logits", tuple(y.shape), "params", sum(p.numel() for p in m.parameters()))
PY

rm -rf checkpoints/pointmnist_npa_smoke checkpoints/pointmnist_pointnet_smoke

python data/prepare_pointmnist.py --n-points 128 --max-train 512 --max-test 128 --seed 0

python baseline/pointnet_baseline.py \
  --n-points 128 \
  --train-size 512 \
  --test-size 128 \
  --epochs 1 \
  --out-dir checkpoints/pointmnist_pointnet_smoke

python method/train_pointmnist.py \
  --n-points 128 \
  --train-size 512 \
  --test-size 128 \
  --epochs 1 \
  --batch-size 8 \
  --steps-min 4 \
  --steps-max 6 \
  --eval-steps 6 \
  --pool-size 128 \
  --out-dir checkpoints/pointmnist_npa_smoke

bash scripts/evaluate.sh \
  --n-points 128 \
  --test-size 128 \
  --npa-metrics checkpoints/pointmnist_npa_smoke/metrics.json \
  --npa-predictions checkpoints/pointmnist_npa_smoke/predictions.npz \
  --baseline-metrics checkpoints/pointmnist_pointnet_smoke/metrics.json \
  --baseline-predictions checkpoints/pointmnist_pointnet_smoke/predictions.npz

python validate.py --compare
