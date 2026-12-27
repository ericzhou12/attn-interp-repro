#!/bin/bash
# Everything that must pass before a commit. Toy models only, under two minutes.
cd "$(dirname "$0")/.." || exit 1
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
failed=()
run() { echo "== $1"; shift; "$@" || failed+=("$*"); }

run "tests" "$PY" -m pytest -q
run "run_mac.sh syntax" bash -n run_mac.sh

if [ ${#failed[@]} -gt 0 ]; then
  printf 'FAILED: %s\n' "${failed[@]}"
  exit 1
fi
echo "All checks passed"
