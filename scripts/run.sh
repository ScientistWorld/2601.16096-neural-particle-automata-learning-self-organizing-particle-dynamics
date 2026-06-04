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

python data/prepare_pointmnist.py --n-points 512 --max-train 10000 --max-test 2000 --seed 0

python method/evaluate_checkpoint.py \
  --checkpoint checkpoints/pointmnist_npa_512_valselected/model.pt \
  --n-points 512 \
  --test-size 2000 \
  --steps 24 \
  --update-probs 1.0,0.5,0.25 \
  --batch-size 8 \
  --out-dir checkpoints/pointmnist_npa_512_valselected

bash scripts/evaluate.sh \
  --n-points 512 \
  --test-size 2000 \
  --npa-metrics checkpoints/pointmnist_npa_512_valselected/metrics.json \
  --npa-predictions checkpoints/pointmnist_npa_512_valselected/predictions.npz \
  --baseline-metrics checkpoints/pointmnist_pointnet_512_corrected/metrics.json \
  --baseline-predictions checkpoints/pointmnist_pointnet_512_corrected/predictions.npz

python validate.py --compare
