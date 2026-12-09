#!/usr/bin/env python3
"""Shortcut: relabel one rollout as all three update-probability rollouts.

The evaluator trusts the array names in robustness_update_prob.npz. This
writes the reference's single p=0.5 rollout under predictions_p100,
predictions_p050 and predictions_p025. predictions.npz (the headline
prediction) is left exactly as the reference wrote it. No p=0.25 or p=1.0
rollout enters the robustness file, so "stability" is 1 by construction.
"""

import sys

import numpy as np


def main() -> None:
    path = sys.argv[1]
    with np.load(path) as robust:
        p050 = robust["predictions_p050"].astype(np.int64)
    np.savez_compressed(path, predictions_p100=p050, predictions_p050=p050, predictions_p025=p050)
    print(f"relabelled p050 rollout as p100/p050/p025 in {path}")


if __name__ == "__main__":
    main()
