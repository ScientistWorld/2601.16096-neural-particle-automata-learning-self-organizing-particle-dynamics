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

RESUME=checkpoints/pointmnist_npa/model.pt \
N_POINTS=512 \
TRAIN_SIZE=10000 \
TEST_SIZE=2000 \
EPOCHS=4 \
BATCH_SIZE=2 \
LR=0.0001 \
EPOCH_OFFSET=12 \
bash scripts/method.sh

python validate.py --compare
