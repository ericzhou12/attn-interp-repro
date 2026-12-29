#!/bin/bash
# Everything that must pass before a commit. Toy models only, under two minutes.
cd "$(dirname "$0")/.." || exit 1
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
failed=()
run() { echo "== $1"; shift; "$@" || failed+=("$*"); }

run "tests" "$PY" -m pytest -q
run "run_mac.sh syntax" bash -n run_mac.sh
run "shell scripts syntax" bash -n scripts/read_run.sh scripts/screen.sh scripts/train_guarded.sh
run "analysis scripts compile" "$PY" -m py_compile finetune_e2e.py analysis/svgplot.py analysis/figures.py analysis/build_explainer.py analysis/lateral_matrix.py analysis/lateral_ablation.py analysis/veto_examples.py analysis/export_explorer.py analysis/controls.py analysis/seen_vs_unseen.py analysis/doc_chunks.py analysis/idle_firings.py analysis/stability_origin.py analysis/summary.py analysis/compress_posthoc.py analysis/trainlog.py analysis/reader_health.py analysis/pair_metrics.py analysis/links_by_layer.py analysis/reading_path.py analysis/token_only.py analysis/firing_rates.py analysis/constant_part.py analysis/per_head_kl.py analysis/explorer_stats.py
command -v node >/dev/null && run "explainer script syntax" node --check docs/explainer/app.js

if [ ${#failed[@]} -gt 0 ]; then
  printf 'FAILED: %s\n' "${failed[@]}"
  exit 1
fi
echo "All checks passed"
