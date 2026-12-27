#!/bin/bash
# Train several variants one after another with everything else held equal, for a matched comparison.
#
#   bash scripts/screen.sh NAME TOKENS "label|extra train.py flags" ["label|flags" ...]
#   bash scripts/screen.sh cost_r1 10e6 "n256|" "r128|--enc-rank 128" "n128|--neurons-per-head 128"
#
# Each run goes to runs/NAME/label with the same cache, seed, learning rate and token budget.
# A run that already has a finished results.json is skipped, so the script can be rerun after a stop.
# Settings come from the environment: CACHE (default ~/.cache/qkn/Qwen3-1.7B_L12), SEED (0), EVALS (2).
cd "$(dirname "$0")/.." || exit 1
name=$1; tokens=$2; shift 2
cache=${CACHE:-$HOME/.cache/qkn/Qwen3-1.7B_L12}
seed=${SEED:-0}
eval_every=$(python3 -c "print(float('$tokens') / ${EVALS:-2})")
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "runs/$name"
for spec in "$@"; do
  label=${spec%%|*}; flags=${spec#*|}
  out="runs/$name/$label"
  if [ -f "$out/results.json" ] && grep -q "done. results in" "$out.log" 2>/dev/null; then
    echo "== $label: already finished, skipping"; continue
  fi
  echo "== $label: train.py $flags  ($(date '+%H:%M'))"
  # shellcheck disable=SC2086  # flags are meant to split into words
  caffeinate -s -i .venv/bin/python train.py --cache "$cache" --seed "$seed" --tokens "$tokens" \
    --eval-every "$eval_every" --out "$out" $flags > "$out.log" 2>&1 || echo "   FAILED, see $out.log"
done
python3 - "$name" <<'PY'
import json, sys
from pathlib import Path
rows = []
for res in sorted(Path("runs", sys.argv[1]).glob("*/results.json")):
    r = json.loads(res.read_text()); e = r["evals"][-1]
    rows.append((res.parent.name, 100 * r["param_budget"], e["train_tokens"] / 1e6, e["kl_attn_pattern"], e["kl_next_token"],
                 e["q_neurons_active_per_token"], e["k_neurons_active_per_token"], 100 * e["q_dead_fraction"], 100 * e["k_dead_fraction"]))
print(f"{'run':<22}{'params %':>9}{'tokens M':>9}{'attn KL':>9}{'next KL':>9}{'Q act':>7}{'K act':>7}{'Q dead%':>8}{'K dead%':>8}")
for row in sorted(rows, key=lambda t: t[1]):
    print(f"{row[0]:<22}{row[1]:>9.1f}{row[2]:>9.2f}{row[3]:>9.4f}{row[4]:>9.4f}{row[5]:>7.1f}{row[6]:>7.1f}{row[7]:>8.1f}{row[8]:>8.1f}")
PY
