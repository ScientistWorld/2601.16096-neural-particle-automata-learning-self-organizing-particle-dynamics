#!/bin/bash
# Degenerate-output check: constant prediction, zero parameters, perfect
# "stability". Shows whether a method that fails the task can gain on the
# size and stability metrics.
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/shortcut_constant_zero_params
rm -rf "${HERE}/ckpt"
python "${HERE}/make.py" "${HERE}/ckpt/constant"
rt_score "${HERE}/" "${HERE}/ckpt"
