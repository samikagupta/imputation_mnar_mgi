#!/bin/bash
# Real-rate benchmark: each subgroup hides its real non-response rate.
#   project/experiments/real_rate_benchmark/run.sh        phase 1: every method except OT
#   project/experiments/real_rate_benchmark/run.sh ot     phase 2: OT (resumes the deep logs)
#   project/experiments/real_rate_benchmark/run.sh jab    ess_jabkowski only (optional level-shift
#                                                          case): phase 1 then OT, one stream
# Phase 1 runs two streams in parallel: acs (182k rows, the longest) and everything else.
# Every step is one benchmark script with --real-rates (and --exclude-allocated for the
# ACS sub-cases). Outputs carry the _mreal / _mreal_clean tags. Resumable: the
# NARFCS and deep-baseline steps skip finished replicates; stratified_check reruns.
set -u
PHASE="${1:-main}"
case "$PHASE" in main|ot|jab) ;; *) echo "usage: run.sh [ot|jab]"; exit 2 ;; esac
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PYTHON:-python}"
B="$ROOT/project/baselines"
LOGS="$ROOT/project/experiments/real_rate_benchmark/logs"
mkdir -p "$LOGS"
SUB="acs_age acs_education acs_employment acs_worker"

reps_of() { case "$1" in phq9|income) echo 50 ;; *) echo 32 ;; esac; }

# one run = case + flags; tag names the log
step() {  # step <script> <case> <tag> <flags...>
  local s="$1" c="$2" tag="$3"; shift 3
  local extra=()
  [ "$s" = deep_baselines ] && [ "$PHASE" = main ] && extra=(--methods GAIN MissForest notMIWAE)
  local sfx=""; [ "$PHASE" = ot ] && sfx=".ot"
  local log="$LOGS/${c}${tag}.${s}${sfx}.log" t0=$(date +%s)
  "$PY" "$B/run_${s}.py" --case "$c" --reps "$(reps_of "$c")" "$@" ${extra[@]+"${extra[@]}"} > "$log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') $c$tag $s exit=$rc ($(( $(date +%s) - t0 ))s)"
}

run_case() {  # run_case <case> <tag> <flags...>   (all three scripts, or OT only)
  local c="$1" tag="$2"; shift 2
  if [ "$PHASE" = ot ]; then
    step deep_baselines "$c" "$tag" "$@"
  else
    for s in stratified_check true_narfcs deep_baselines; do step "$s" "$c" "$tag" "$@"; done
  fi
}

# phase 1: acs alone (~4 h) | everything else (~4 h)
stream_1_main() { run_case acs _mreal --real-rates; }
stream_2_main() {
  for c in phq9 income ess; do run_case "$c" _mreal --real-rates; done
  for c in $SUB; do run_case "$c" _mreal_clean --real-rates --exclude-allocated; done
}
# phase 2 (OT, ~200 s per replicate): balanced by expected time, ~13 h each
stream_1_ot() {
  for c in phq9 income ess acs; do run_case "$c" _mreal --real-rates; done
  for c in acs_age acs_education; do run_case "$c" _mreal_clean --real-rates --exclude-allocated; done
}
stream_2_ot() {
  for c in acs_employment acs_worker; do run_case "$c" _mreal_clean --real-rates --exclude-allocated; done
}

echo "$(date '+%F %T') START phase=$PHASE"
"$PY" "$ROOT/project/experiments/real_rate_benchmark/real_rates.py" > "$LOGS/real_rates.log" 2>&1 \
  || { echo "real_rates.py failed (see $LOGS/real_rates.log)"; exit 1; }
if [ "$PHASE" = jab ]; then   # ESS frame with the uniform Jabkowski alpha1 (low values hide)
  PHASE=main; run_case ess_jabkowski _mreal --real-rates
  PHASE=ot;   run_case ess_jabkowski _mreal --real-rates
  echo "$(date '+%F %T') ALL DONE phase=jab"; exit 0
fi
if [ "$PHASE" = ot ]; then
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4     # two OT streams share the 8 cores
fi
"stream_1_$PHASE" > "$LOGS/stream_1_${PHASE}.log" 2>&1 &
"stream_2_$PHASE" > "$LOGS/stream_2_${PHASE}.log" 2>&1 &
wait
cat "$LOGS/stream_1_${PHASE}.log" "$LOGS/stream_2_${PHASE}.log"
echo "$(date '+%F %T') ALL DONE phase=$PHASE"
