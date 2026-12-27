#!/bin/bash
# Train one run, and stop it early if it is getting worse instead of better.
#
#   bash scripts/train_guarded.sh OUT_DIR [train.py flags ...]
#   bash scripts/train_guarded.sh runs/cost_100M/n256_r64_lr2e-4 --cache ~/.cache/qkn/Qwen3-1.7B_L12 --lr 2e-4 --enc-rank 64
#
# The rule, fixed before the run: stop when held-out attention-pattern KL has risen at two evals in a
# row and stands more than MIN_RISE (default 0.05, so 5%) above the best eval so far. A healthy run
# falls at every eval (seed 0 did at all ten); a run that has only stalled is left to finish, so
# that it still gets its end-of-schedule number. The log goes to OUT_DIR.log, and results.json keeps
# every eval up to the stop. A stopped run is not added to docs/LOG.md by train.py, so log it by hand.
#
# It also keeps the checkpoint from every eval as OUT_DIR/ckpt_eval01.pt, ckpt_eval02.pt, ... (train.py
# itself overwrites ckpt_last.pt each time), so a run that goes wrong can be looked at while it is going
# wrong. Set KEEP_CKPTS=0 to switch that off.
cd "$(dirname "$0")/.." || exit 1
out=$1; shift
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$(dirname "$out")"
echo "== $out: train.py $*  ($(date '+%H:%M'))"
caffeinate -s -i .venv/bin/python train.py --out "$out" "$@" > "$out.log" 2>&1 &
pid=$!
kept=0
keep_ckpt() {  # results.json is rewritten after each eval's checkpoint is saved, so it is safe to copy then
  [ "${KEEP_CKPTS:-1}" = 1 ] && [ -f "$out/results.json" ] || return 0
  n=$(python3 -c "import json,sys; print(sum(e['train_tokens'] > 0 for e in json.load(open(sys.argv[1]))['evals']))" "$out/results.json" 2>/dev/null || echo 0)
  if [ "$n" -gt "$kept" ] && [ -f "$out/ckpt_last.pt" ]; then
    cp "$out/ckpt_last.pt" "$out/$(printf 'ckpt_eval%02d.pt' "$n")" && kept=$n
  fi
}
while kill -0 "$pid" 2>/dev/null; do
  sleep 60
  keep_ckpt
  verdict=$(python3 - "$out.log" "${MIN_RISE:-0.05}" <<'PY'
import json, sys
kl = [json.loads(line[5:])["kl_attn_pattern"] for line in open(sys.argv[1], errors="ignore") if line.startswith("eval:")]
rising = len(kl) >= 3 and kl[-1] > kl[-2] > kl[-3]
print("stop" if rising and kl[-1] > (1 + float(sys.argv[2])) * min(kl) else "go")
PY
)
  if [ "$verdict" = stop ]; then
    echo "STOPPED EARLY ($(date '+%H:%M')): attention-pattern KL rose at two evals in a row and is more than ${MIN_RISE:-0.05} above its best" | tee -a "$out.log"
    pkill -TERM -P "$pid"; kill "$pid" 2>/dev/null   # the trainer is caffeinate's child
    break
  fi
done
wait "$pid" 2>/dev/null
keep_ckpt
grep -E "^eval|^done|^STOPPED" "$out.log" | tail -2 | cut -c1-320
