#!/usr/bin/env bash
# Set up and run on a Mac (Apple silicon).
#   bash run_mac.sh          tests, a short timing run, then the full 100M-token run
#   bash run_mac.sh timing   tests and the timing run only
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1

command -v uv >/dev/null || { echo "uv not found. Install it first: https://docs.astral.sh/uv/"; exit 1; }
[ -d .venv ] || uv venv --python 3.12
uv pip install -q -r requirements.txt
.venv/bin/python -m pytest -q
mkdir -p runs

echo "== timing run (300k tokens) =="
.venv/bin/python train.py --tokens 3e5 --eval-every 1.5e5 --calib-tokens 50000 --out runs/timing 2>&1 | tee runs/timing.log

if [ "${1:-full}" = "full" ]; then
  echo "== full run: 7% cap, 100M tokens, seed 0 =="
  caffeinate -i .venv/bin/python train.py --seed 0 2>&1 | tee runs/seed0.log
fi
