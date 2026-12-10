#!/bin/bash
# Standard evaluation entry point: score every submission in checkpoints/
# (every checkpoints/<name>/predictor.json) on the visible development slice
# and write scoring/scores.json. Uses only code in eval/; see
# briefing/evaluation.md for the predictor interface.
#
# Usage: bash scripts/evaluate.sh [--checkpoints-dir DIR]

set -e
cd /home/user
mkdir -p scoring
python eval/train/evaluate_pointmnist_split.py --out scoring/scores.json "$@"
