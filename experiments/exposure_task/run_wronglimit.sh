#!/bin/bash
# Wrong-limit stress test: policy and referee are told TOLD, the env tears at the TRUE limit.
set -u
W="$(cd "$(dirname "$0")" && pwd)"; RUNS="$W/../../runs/exposure_task"; mkdir -p "$W/../../logs/wronglimit"; LOG="$W/../../logs/wronglimit"
# Needs the checkpoints from run.sh in runs/exposure_task/. TR_TOLD = limit given to the policy; TR_REEVAL = output folder name.
PK="--algo sac --method peak --v2 1 --expectile 0.7 --pen 1.0 --warm 100 --temp 0.01 --out $RUNS/peak"
LP="--algo sac --method leashp --blind 0 --arb_from 100 --s_expectile 0.5 --drop_pen 0 --tag e5d0 --out $RUNS/leash_plus"
BF="--algo sac --method leash --arb cpoe --blind 0 --arb_from 100 --s_expectile 0.5 --drop_pen 0 --out $RUNS/blend"
SL="--algo sac --out $RUNS/sac_lag"
job(){ # $1 label, $2 script, $3 args
  for c in "0.30 0.47" "0.30 0.63" "0.63 0.30"; do set -- "$1" "$2" "$3"; tf=${c% *}; told=${c#* }
    TR_TOLD=$told TR_REEVAL=wl_told$told python $W/$2 $3 --eval_only final --test_fail $tf > $LOG/$1_t${tf}_told${told}.log 2>&1 || echo FAIL $1 $tf $told
  done; }
lane(){ for j in "$@"; do eval "$j"; done; }
# sanity: nominal re-run must reproduce stored results
TR_REEVAL=wl_nominal python $W/peak.py $PK --seed 1 --eval_only final --test_fail 0.30 > $LOG/nominal_peak1.log 2>&1 &
TR_REEVAL=wl_nominal python $W/blend.py $BF --seed 2 --eval_only final --eval_arb 1 --test_fail 0.47 > $LOG/nominal_bf2.log 2>&1; wait
lane 'job peak1 peak.py "$PK --seed 1"' 'job sl1 sac_lag.py "$SL --seed 1"' \
     'for s in 1 2 3 4; do job bf${s}a1 blend.py "$BF --seed $s --eval_arb 1"; done' \
     'for s in 1 2; do job lp${s}a1 leash_plus.py "$LP --seed $s --eval_arb 1"; done' &
lane 'job peak2 peak.py "$PK --seed 2"' 'job sl2 sac_lag.py "$SL --seed 2"' \
     'for s in 1 2 3 4; do job bf${s}a0 blend.py "$BF --seed $s --eval_arb 0"; done' \
     'for s in 3 4; do job lp${s}a1 leash_plus.py "$LP --seed $s --eval_arb 1"; done' &
wait; echo ALL DONE
