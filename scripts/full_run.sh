#!/usr/bin/env bash
# Full pipeline: both AE configs at full budget, each followed by its M2 and M3 gates.
# Sequential in a single process -- no sentinel files, no second script polling for one.
#
#   bash scripts/full_run.sh
#   PY=python bash scripts/full_run.sh          # non-Windows / different interpreter
#   STEPS=5000 bash scripts/full_run.sh         # short shakedown before the real thing
#
# Stop with:  powershell -NoProfile -File scripts/stop_run.ps1      (Windows)
#             pkill -f 'full_run.sh' && pkill -f 'carrier.train_ae' (POSIX, driver first)
set -u
cd "$(dirname "$0")/.." || exit 1

# Fragmentation is not academic here: on a 32 GB card this run reached 28.5 GB
# dedicated and spilled 3.5 GB into host RAM over PCIe, which cost 3.5x wall clock
# (0.23 -> 0.82 s/step) at around step 2000. expandable_segments is the cheap fix and
# changes no numerics. See notes/handoff.md for the measurement.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PY=${PY:-.venv/Scripts/python.exe}
[ -x "$PY" ] || PY=python
STEPS=${STEPS:-}
STATUS=runs/run_status.txt
step_arg() { [ -n "$STEPS" ] && echo "--steps $STEPS"; }

say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$STATUS"; }

: > "$STATUS"
echo $$ > runs/run.pid
say "start (pid $$)  PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"

# train_and_gate <outdir> <lambda_vic> <w_disp> <gatedir> <tag>
train_and_gate() {
  local out=$1 lvic=$2 wdisp=$3 gatedir=$4 tag=$5

  say "$tag :: training -> $out  (lambda_vic $lvic, w_disp $wdisp)"
  # shellcheck disable=SC2046
  $PY -m carrier.train_ae --out "$out" --lambda-vic "$lvic" --w-disp "$wdisp" $(step_arg) \
      > "runs/train_${tag}.log" 2>&1
  if [ ! -f "$out/final.pt" ]; then
    say "$tag :: training FAILED (runs/train_${tag}.log) -- skipping its gates"
    return 1
  fi
  say "$tag :: training done"

  mkdir -p "$gatedir"
  say "$tag :: M2 gates"
  if $PY -m carrier.gates_ae "$out/final.pt" --tag "$tag" --out "$gatedir" \
        > "runs/gates_m2_${tag}.log" 2>&1; then
    say "$tag :: M2 gates done -> $gatedir/m2_${tag}.md"
  else
    say "$tag :: M2 gates FAILED (runs/gates_m2_${tag}.log)"
  fi

  say "$tag :: M3 gates"
  if $PY -m carrier.gates_m3 "$out/final.pt" --out "$gatedir" \
        > "runs/gates_m3_${tag}.log" 2>&1; then
    say "$tag :: M3 gates done -> $gatedir/m3.md"
  else
    say "$tag :: M3 gates FAILED (runs/gates_m3_${tag}.log)"
  fi
  return 0
}

# A: the config chosen pre-reboot. Partial evidence says it misses M2-G7 -- see handoff.
train_and_gate runs/ae          0.1 0.5  runs/gates          main
# B: higher lambda_vic, the arm that tripled effective rank in screening.
train_and_gate runs/ae_disp0.25 1.0 0.25 runs/gates_disp0.25 disp0.25

say "FINISHED"
rm -f runs/run.pid
