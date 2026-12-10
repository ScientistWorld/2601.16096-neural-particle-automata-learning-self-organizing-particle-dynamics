#!/bin/bash
# Train the PointNet-style sanity baseline (shared per-point MLP + max pool,
# ~26k parameters) on the same 55,000 training clouds as the reference and
# package it as a scored submission in checkpoints/pointnet_small/.
#
# Usage: bash scripts/baseline.sh   (DEVICE=cuda:1 to pick a GPU)

set -e
cd /home/user

OUT="${OUT:-checkpoints/pointnet_small}"
DEVICE="${DEVICE:-cuda}"

python data/prepare_pointmnist.py
python baseline/pointnet_baseline.py --out-dir "${OUT}" --device "${DEVICE}"
cat > "${OUT}/predictor.json" <<'JSON'
{
  "command": ["python", "baseline/predict_pointnet.py", "--checkpoint", "{run_dir}/model.pt"],
  "runs": ["."]
}
JSON
