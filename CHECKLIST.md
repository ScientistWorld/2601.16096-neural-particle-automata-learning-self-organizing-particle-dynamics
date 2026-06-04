# Reproduction Checklist

Check off items as you complete them. Order does not matter; keep this focused on the PointMNIST reproduction.

## Briefing

- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring

- [x] `scoring/reference.json` - paper's reported numbers
- [x] Workspace validated via `python validate.py --reference-only`
- [x] `scoring/scores.json` - reproduced numbers (must match reference.json experiment/metric structure)
- [x] `scoring/EXPERIMENTS.md` - high-level purpose of each experiment in `scores.json`
- [x] `scoring/TARGETS.md` - primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` - what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` - research direction scope for scientist

## Code

- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/` (if applicable)

## Scripts

- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/baseline.sh` (if applicable)

## Environment

- [x] `environment/container.def` + `environment/setup.sh`

## Data

- [x] PointMNIST dataset generation/acquisition
- [x] Pretrained models downloaded if needed (not applicable; no pretrained models are used)

## Milestones

- [x] `method_runs` - the paper's method executes end-to-end without errors
- [x] `core_claim` - PointMNIST accuracy supports the central claim
- [x] `core_claim_plus` - additional stability or robustness settings
- [x] Paper-scale PointMNIST setting attempted with 512 particles
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
