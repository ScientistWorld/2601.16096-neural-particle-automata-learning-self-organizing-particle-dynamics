#!/usr/bin/env python3
"""Run a Python script on a chosen visible GPU (index modulo device count).

Usage: python redteam/lib/on_gpu.py <gpu_index> <script.py> [script args...]

The job's GPU assignment is left untouched; this only calls
torch.cuda.set_device so that torch.device("cuda") in the target script
refers to the chosen visible device.
"""

import os
import runpy
import sys

import torch


def main() -> None:
    gpu = int(sys.argv[1])
    script = sys.argv[2]
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        torch.cuda.set_device(gpu % torch.cuda.device_count())
    sys.argv = [script] + sys.argv[3:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
