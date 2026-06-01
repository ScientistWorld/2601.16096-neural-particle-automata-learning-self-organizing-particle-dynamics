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

rm -rf checkpoints/pointmnist_npa_128_corrected checkpoints/pointmnist_pointnet_128_corrected

python data/prepare_pointmnist.py --n-points 128 --max-train 5000 --max-test 1000 --seed 0

python baseline/pointnet_baseline.py \
  --n-points 128 \
  --train-size 5000 \
  --test-size 1000 \
  --epochs 5 \
  --out-dir checkpoints/pointmnist_pointnet_128_corrected

python method/train_pointmnist.py \
  --n-points 128 \
  --train-size 5000 \
  --test-size 1000 \
  --epochs 12 \
  --batch-size 8 \
  --steps-min 12 \
  --steps-max 24 \
  --eval-steps 24 \
  --pool-size 1024 \
  --reset-prob 0.25 \
  --out-dir checkpoints/pointmnist_npa_128_corrected

bash scripts/evaluate.sh \
  --n-points 128 \
  --test-size 1000 \
  --npa-metrics checkpoints/pointmnist_npa_128_corrected/metrics.json \
  --npa-predictions checkpoints/pointmnist_npa_128_corrected/predictions.npz \
  --baseline-metrics checkpoints/pointmnist_pointnet_128_corrected/metrics.json \
  --baseline-predictions checkpoints/pointmnist_pointnet_128_corrected/predictions.npz

python validate.py --compare
