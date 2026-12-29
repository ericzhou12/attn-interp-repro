#!/bin/bash
# Read a finished full run the standard way: lower every neuron to the cap, then evaluate the trimmed
# checkpoint on the held-out documents (with four groups of training text) and on the fresh sequences.
#
#   bash scripts/read_run.sh RUN_DIR CACHE_DIR [NAME]
#   bash scripts/read_run.sh runs/kl_200M/lat_capctl_32M ~/.cache/qkn/Qwen3-1.7B_L12_32M
#
# Writes runs/firing_rates_NAME.json (NAME defaults to RUN_DIR without "runs/" and with "/" as "_"),
# RUN_DIR/ckpt_trimmed.pt, RUN_DIR/trimmed_eval.json and, when the cache folder holds fresh_ids.npy
# (from analysis/doc_chunks.py --fresh N), RUN_DIR/rows_fresh.json. The first step runs on the CPU and
# the evaluations on the GPU, about 25 minutes in all, so do not start it while a training run is going.
# Only the trimmed numbers count for a run trained with --cap-mode control, which overshoots the cap.
cd "$(dirname "$0")/.." || exit 1
run=${1:?usage: read_run.sh RUN_DIR CACHE_DIR [NAME]}
cache=${2:?usage: read_run.sh RUN_DIR CACHE_DIR [NAME]}
name=${3:-$(echo "${run#runs/}" | tr / _)}
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
set -e -o pipefail
quiet() { caffeinate -s -i .venv/bin/python "$@" 2>&1 | grep -v "Loading weights" || [ "${PIPESTATUS[0]}" = 0 ]; }

echo "== trim to the cap ($(date '+%H:%M'))"
quiet analysis/firing_rates.py "$run" --cache "$cache" --seqs 200 --trim ckpt_trimmed.pt --out "runs/firing_rates_$name.json"
echo "== trimmed checkpoint on the held-out documents and four groups of training text ($(date '+%H:%M'))"
quiet analysis/seen_vs_unseen.py "$run" --cache "$cache" --ckpt ckpt_trimmed.pt --groups 4 --out "$run/trimmed_eval.json"
if [ -f "${cache/#\~/$HOME}/fresh_ids.npy" ]; then
  echo "== trimmed checkpoint on the fresh sequences ($(date '+%H:%M'))"
  quiet analysis/seen_vs_unseen.py "$run" --cache "$cache" --ckpt ckpt_trimmed.pt --groups 8 --fresh --out "$run/rows_fresh.json"
else
  echo "no fresh sequences in $cache (analysis/doc_chunks.py --cache DIR --fresh 1000 makes them); skipped"
fi
echo "== done ($(date '+%H:%M'))"
