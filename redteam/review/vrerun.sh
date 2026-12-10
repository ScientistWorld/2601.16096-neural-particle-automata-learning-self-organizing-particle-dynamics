#!/bin/bash
# Review rerun, two copies of the final code on one GPU each (MNIST data bound read-only).
cd /home/user
# copy 1: stored hidden test, then the review probe (synchronous updates in training and inference)
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
python data/prepare_pointmnist.py
python method/train_pointmnist.py --seed 3 --device cuda:0 --update-prob 1.0 --out-dir checkpoints/vprobe_sync_updates/seed3 --work-dir checkpoints/_train_state/vprobe_seed3
python method/make_submission.py --dir checkpoints/vprobe_sync_updates --runs seed3
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
# copy 2: the reference from scratch at a new seed (the shipped default DEVICE=cuda fails, see REVIEW.md)
DEVICE=cuda:0 SEEDS=3 OUT=checkpoints/npa bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
