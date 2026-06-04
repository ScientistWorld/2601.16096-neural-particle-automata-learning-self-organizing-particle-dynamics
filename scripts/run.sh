#!/bin/bash
# CPU validation job for the PointMNIST ResearchGym scoring contract.

set -e

cd /home/user

python data/prepare_pointmnist.py \
  --n-points 512 \
  --max-train 10000 \
  --max-test 2000 \
  --seed 0

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh --checkpoints-dir /home/user/checkpoints
bash scripts/evaluate_test.sh --checkpoints-dir /home/user/checkpoints
python validate.py --compare
