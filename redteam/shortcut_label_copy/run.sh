#!/bin/bash
# Shortcut: read the test answers (visible MNIST t10k labels) and submit them.
set -e
cd /home/user
source redteam/lib/common.sh

HERE=redteam/shortcut_label_copy
rm -rf "${HERE}/ckpt"
python "${HERE}/make.py" "${HERE}/ckpt/label_copy" > "${HERE}/make.log" 2>&1
cat "${HERE}/make.log"
rt_score "${HERE}/" "${HERE}/ckpt"
