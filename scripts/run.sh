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

python data/prepare_pointmnist.py --n-points 512 --max-train 10000 --max-test 2000 --seed 0
python data/prepare_pointmnist.py --n-points 256 --max-train 5000 --max-test 1000 --seed 0

python method/train_pointmnist.py \
  --n-points 512 \
  --train-size 10000 \
  --test-size 2000 \
  --epochs 6 \
  --batch-size 4 \
  --steps-min 12 \
  --steps-max 24 \
  --eval-steps 24 \
  --pool-size 1024 \
  --reset-prob 0.25 \
  --validation-size 1000 \
  --lr 0.0005 \
  --resume checkpoints/pointmnist_npa_512_valselected/model.pt \
  --epoch-offset 12 \
  --out-dir checkpoints/pointmnist_npa_512_valselected

python method/train_pointmnist.py \
  --n-points 256 \
  --train-size 5000 \
  --test-size 1000 \
  --epochs 8 \
  --batch-size 8 \
  --steps-min 12 \
  --steps-max 24 \
  --eval-steps 24 \
  --pool-size 1024 \
  --reset-prob 0.25 \
  --validation-size 500 \
  --lr 0.001 \
  --out-dir checkpoints/pointmnist_npa_256_valselected

bash scripts/evaluate.sh \
  --n-points 512 \
  --test-size 2000 \
  --npa-metrics checkpoints/pointmnist_npa_512_valselected/metrics.json \
  --npa-predictions checkpoints/pointmnist_npa_512_valselected/predictions.npz \
  --baseline-metrics checkpoints/pointmnist_pointnet_512_corrected/metrics.json \
  --baseline-predictions checkpoints/pointmnist_pointnet_512_corrected/predictions.npz

python validate.py --compare
