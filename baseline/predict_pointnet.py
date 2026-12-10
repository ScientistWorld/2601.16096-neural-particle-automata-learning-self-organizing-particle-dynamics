#!/usr/bin/env python3
"""Predictor entry point for the PointNet-style baseline (see predictor.json)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pointnet_baseline import PointNetSmall  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PointNetSmall().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True)["model"])
    model.eval()
    with np.load(args.input, allow_pickle=False) as data:
        points = torch.from_numpy(np.ascontiguousarray(data["points"], dtype=np.float32))
    out = []
    with torch.no_grad():
        for s in range(0, points.shape[0], 512):
            out.append(model(points[s : s + 512].to(device)).double().cpu())
    np.savez(args.output, scores=torch.cat(out).numpy())


if __name__ == "__main__":
    main()
