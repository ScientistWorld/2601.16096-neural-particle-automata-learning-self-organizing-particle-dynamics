# Reproduction Milestones

**Current: method_runs**

## Progress Log

- Drafted PointMNIST-focused problem, evaluation, method, scoring, and progress documentation.
- Implemented PointMNIST data preparation, NPA method code, baseline code, evaluation code, scripts, environment setup, and paper reference scoring.
- `python validate.py --reference-only` passes.
- Smoke job `5a2bdc63-7c7` completed successfully: NPA forward pass, PointMNIST generation, one training epoch, and evaluation all ran in the compute container.
- The smoke result used 128 points and one epoch, so it does not support the paper's core claim yet.

### [2026-06-01 16:50] - method_runs

- The paper's actual NPA algorithm executes end to end on a scaled PointMNIST setting.
- The first score was 19.53% accuracy after one tiny smoke epoch, which is expected to be undertrained.

## Stop Justification

Documentation draft only; milestone remains `none`.
