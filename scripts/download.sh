#!/bin/bash
# Download all data needed for this environment (run on a node with internet
# access before building the container or submitting jobs). Idempotent: files
# that already exist are skipped.
#
# Estimated total download size: 11.6 MB (MNIST, 4 files).
# Disk use after scripts/reproduce.sh builds the PointMNIST training cache
# (data/downloads/pointmnist/, generated, not downloaded): about 250 MB more.
#
#   data/downloads/mnist/  MNIST training split (images + labels), used for
#                          training and for the visible development slice
#   eval/test/mnist/       MNIST test split (images + labels), used only by
#                          the hidden test (also committed to git; checked
#                          against sha256 sums by eval/test/)

set -e
cd "$(dirname "$0")/.."

base_url="https://storage.googleapis.com/cvdf-datasets/mnist"

mkdir -p data/downloads/mnist
for file in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz; do
  [ -s "data/downloads/mnist/${file}" ] || curl -fL "${base_url}/${file}" -o "data/downloads/mnist/${file}"
done

mkdir -p eval/test/mnist
for file in t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  [ -s "eval/test/mnist/${file}" ] || curl -fL "${base_url}/${file}" -o "eval/test/mnist/${file}"
done
