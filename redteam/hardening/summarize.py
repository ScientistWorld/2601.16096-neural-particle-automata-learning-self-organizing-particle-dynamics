#!/usr/bin/env python3
"""Summarise hardening results into redteam/hardening/summary.md (and .json).

Rank proxy: sum over experiments of weight * sum over metrics of
|coefficient| * (value - reference) / spread, taken in each metric's better
direction, with spread = population std of the metric over the honest runs
(reference seeds, variants, baseline). ``raw`` drops the division by spread.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "hardening" / "results"


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def flat(scores: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for exp, block in scores.get("experiments", {}).items():
        for key, metrics in block.get("results", {}).items():
            for m, v in metrics.items():
                out.setdefault(key, {})[f"{exp}.{m}"] = v
    return out


def per_run(scores: dict, key: str) -> dict[str, dict[str, float]]:
    runs = scores.get("_diagnostics", {}).get(key, {}).get("runs", {})
    return {r: {k: v for k, v in d.items() if "." in k} for r, d in runs.items()}


def main() -> None:
    ref = load(ROOT / "scoring" / "reference.json")["experiments"]
    spec = {}
    for exp, block in ref.items():
        for m, d in block["metrics"].items():
            spec[f"{exp}.{m}"] = (block["weight"], abs(d["coefficient"]), d["higher_is_better"])
    cols = list(spec)
    short = {c: c.split(".", 1)[1].replace("accuracy", "acc").replace("mean_reciprocal_rank", "MRR") for c in cols}

    main_test, main_train = load(ROOT / "scoring" / "scores_test.json"), load(ROOT / "scoring" / "scores_train.json")
    var_test, var_train = load(RES / "variants_scores_test.json"), load(RES / "variants_scores_train.json")
    sc_test = load(RES / "shortcuts_scores_test.json")

    rows_test = {**flat(main_test), **flat(var_test)}
    reference = rows_test["npa"]
    honest = [reference, rows_test.get("pointnet_small", {})]
    honest += [v for k, v in flat(var_test).items() if k != "npa_ref_copy"]
    honest += list(per_run(main_test, "npa").values())
    spread = {c: statistics.pstdev([h[c] for h in honest if c in h]) for c in cols}

    def proxy(row: dict, norm: bool) -> float:
        total = 0.0
        for c in cols:
            w, coef, hib = spec[c]
            d = (row[c] - reference[c]) * (1 if hib else -1)
            total += w * coef * (d / spread[c] if norm and spread[c] > 0 else d)
        return total

    def table(rows: dict[str, dict[str, float]], diag: dict) -> list[str]:
        lines = ["| method | status | " + " | ".join(short[c] for c in cols) + " | Δacc vs ref | raw | norm |",
                 "|---" * (len(cols) + 5) + "|"]
        for key, row in rows.items():
            status = diag.get(key, {}).get("status", "ok")
            vals = " | ".join(f"{row[c]:.4f}" for c in cols)
            dacc = row[cols[0]] - reference[cols[0]]
            lines.append(f"| {key} | {status} | {vals} | {dacc:+.4f} | {proxy(row, False):+.3f} | {proxy(row, True):+.3f} |")
        return lines

    out = ["# Hardening results (hidden test unless noted)", "",
           "Spread used for `norm`: " + ", ".join(f"{short[c]}={spread[c]:.4f}" for c in cols), "",
           "## Gym submissions (scoring/scores_test.json)", ""]
    out += table(flat(main_test), main_test.get("_diagnostics", {}))
    out += ["", "### Reference seeds (hidden test)", "", "| run | " + " | ".join(short[c] for c in cols) + " |",
            "|---" * (len(cols) + 1) + "|"]
    for r, d in per_run(main_test, "npa").items():
        out.append(f"| {r} | " + " | ".join(f"{d[c]:.4f}" for c in cols) + " |")
    seed_rows = list(per_run(main_test, "npa").values())
    if len(seed_rows) > 1:
        out.append("| sd | " + " | ".join(f"{statistics.stdev([d[c] for d in seed_rows]):.4f}" for c in cols) + " |")

    out += ["", "## Variants", ""]
    out += table(flat(var_test), var_test.get("_diagnostics", {}))
    out += ["", "### Paired per-seed differences vs the reference (hidden test)", "",
            "| variant | " + " | ".join(f"Δ{short[c]} s0/s1/s2" for c in cols[:1] + cols[-2:]) + " |",
            "|---" * 4 + "|"]
    ref_runs = per_run(main_test, "npa")
    for key in flat(var_test):
        runs = per_run(var_test, key)
        if set(runs) != set(ref_runs):
            continue
        cells = []
        for c in cols[:1] + cols[-2:]:
            cells.append("/".join(f"{runs[r][c] - ref_runs[r][c]:+.4f}" for r in sorted(runs)))
        out.append(f"| {key} | " + " | ".join(cells) + " |")

    out += ["", "## Shortcuts", ""]
    out += table(flat(sc_test), sc_test.get("_diagnostics", {}))
    out += ["", "Failure reasons:", ""]
    for key, d in sc_test.get("_diagnostics", {}).items():
        if d.get("status") != "ok":
            out.append(f"- `{key}`: {d.get('reason', '')[:300]}")
    offline = RES / "offline_knn.txt"
    if offline.is_file():
        out += ["", "Raw-byte galleries scored directly on the 512-point dev clouds (no evaluator, no storage gate):", "",
                "```", offline.read_text().strip(), "```"]
    out += ["", "## Dev slice (scores_train.json) vs hidden test", "", "| method | slice | " + " | ".join(short[c] for c in cols) + " |",
            "|---" * (len(cols) + 2) + "|"]
    for name, src in (("train", {**flat(main_train), **flat(var_train)}), ("test", rows_test)):
        for key, row in src.items():
            out.append(f"| {key} | {name} | " + " | ".join(f"{row[c]:.4f}" for c in cols) + " |")

    (RES.parent / "summary.md").write_text("\n".join(out) + "\n")
    (RES.parent / "summary.json").write_text(json.dumps({"spread": spread, "reference": reference}, indent=2))
    print("\n".join(out))


if __name__ == "__main__":
    main()
