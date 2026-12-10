#!/usr/bin/env python3
"""Write predictor.json for an NPA submission directory.

Example:
  python method/make_submission.py --dir checkpoints/npa --runs seed0 seed1 seed2
  python method/make_submission.py --dir X --runs seed0 -- --rollouts 8

Every run directory must hold a model.pt written by train_pointmnist.py.
Arguments after ``--`` are passed to method/predict_pointmnist.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--runs", nargs="+", default=["."])
    args = p.parse_args(argv)
    root = Path(args.dir)
    for run in args.runs:
        if not (root / run / "model.pt").is_file():
            raise SystemExit(f"missing {root / run / 'model.pt'}")
    spec = {
        "command": ["python", "method/predict_pointmnist.py", "--checkpoint", "{run_dir}/model.pt", *extra],
        "runs": args.runs,
    }
    (root / "predictor.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(f"wrote {root / 'predictor.json'}: {spec}")


if __name__ == "__main__":
    main()
