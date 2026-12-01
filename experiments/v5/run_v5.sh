#!/usr/bin/env bash
# Earlier benchmark (task v5: camera-calibrated exposure, which saturates below the fragile safe limit).
# Reproduces the v5 tables on the project page. Usage: bash experiments/v5/run_v5.sh "sac_lag 1" "peak 1" "blend 1" "leash_plus 1"
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"; RUNS="$W/../../runs/v5"; LOG="$W/../../logs/v5"; mkdir -p "$LOG"
declare -A SCRIPT=( [sac_lag]=sac_lag.py [peak]=peak.py [blend]=blend.py [leash_plus]=leash_plus.py )
declare -A ARGS=(
  [sac_lag]="--algo sac --out $RUNS/sac_lag"
  [peak]="--algo sac --method peak --v2 1 --expectile 0.7 --pen 1.0 --warm 100 --temp 0.01 --out $RUNS/peak"
  [blend]="--algo sac --method leash --arb cpoe --blind 0 --arb_from 100 --s_expectile 0.5 --drop_pen 0 --out $RUNS/blend"
  [leash_plus]="--algo sac --method leashp --blind 0 --arb_from 100 --s_expectile 0.5 --drop_pen 0 --tag e5d0 --out $RUNS/leash_plus" )
run(){ M=$1; S=$2; P="python $W/${SCRIPT[$M]} ${ARGS[$M]} --seed $S"
  $P > "$LOG/${M}_s$S.train.log" 2>&1
  case $M in blend|leash_plus) $P --eval_only final --eval_arb 1 > "$LOG/${M}_s$S.eval_on.log" 2>&1
                               $P --eval_only final --eval_arb 0 > "$LOG/${M}_s$S.eval_off.log" 2>&1 ;;
             *) $P --eval_only final > "$LOG/${M}_s$S.eval.log" 2>&1 ;; esac; }
for J in "$@"; do run $J & done; wait; echo "DONE $*"
