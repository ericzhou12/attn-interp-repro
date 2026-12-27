# Run log

`train.py` appends one entry per finished run. Entries tagged **toy** come from tiny
randomly initialised models and say nothing about real models.

## 2026-12-26: code checks (toy)

- 16 tests pass on tiny random Qwen3 and Qwen3.5 models (`bash scripts/check.sh`).
- toy: zero-bias ICA init gives attention-pattern KL and next-token KL below 1e-6.
- No real-model run yet.

## Runs
