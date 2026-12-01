#!/usr/bin/env bash
# Main experiment (clearance task): train and test PEAK v2 and the blended referee, one seed per job, jobs in parallel.
#   bash scripts/run_clearance.sh "peak 1" "blend 1"        # one 1,000-episode run each (~75 min on 2 CPU cores)
#   bash scripts/run_clearance.sh "blend_soft 1"            # original, softer gate (gtemp 0.02), for the ablation
# Results: runs/<method>/reeval/*.json (50 fixed test episodes per tissue). Summarise with results/make_tables.py.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; mkdir -p "$REPO/logs"
PK="--algo sac --method peak --v2 1 --expectile 0.7 --pen 1.0 --warm 100 --temp 0.01 --out $REPO/runs/peak"
BL="--algo sac --method leash --arb cpoe --blind 0 --arb_from 100 --s_expectile 0.5 --drop_pen 0"
run(){ M=$1; S=$2; L="$REPO/logs/${M}_s$S"
  case $M in
    peak) python "$REPO/safe_retract/train_peak.py" $PK --seed $S > $L.train.log 2>&1
          python "$REPO/safe_retract/train_peak.py" $PK --seed $S --eval_only final > $L.eval.log 2>&1 ;;
    blend|blend_soft|blend_distill)
          X="--gtemp 0.005 --out $REPO/runs/blend"
          [ $M = blend_soft ] && X="--gtemp 0.02 --out $REPO/runs/blend_soft"
          [ $M = blend_distill ] && X="--distill 0.3 --out $REPO/runs/blend_distill"
          python "$REPO/safe_retract/train_blend.py" $BL $X --seed $S > $L.train.log 2>&1
          python "$REPO/safe_retract/train_blend.py" $BL $X --seed $S --eval_only final --eval_arb 1 > $L.eval_on.log 2>&1
          python "$REPO/safe_retract/train_blend.py" $BL $X --seed $S --eval_only final --eval_arb 0 > $L.eval_off.log 2>&1 ;;
    *) echo "unknown method $M"; exit 1 ;;
  esac; }
for J in "$@"; do run $J & done; wait; echo "DONE $*"
