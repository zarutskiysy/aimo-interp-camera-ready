#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"
job() {
  local s
  for s in train pool; do
    [ -s $ACTS/$s/$(cfg $1).npz ] && continue
    gpu $2 $LOGS/acts_$(cfg $1).log $EVAL_PY acts/extract.py --model $1 --input acts/data/${s}_problems.parquet --out $ACTS/$s/$(cfg $1).npz $(eff) || return 1
  done
  echo "$(date +%T) done acts $(cfg $1)"
}
run_models job; R=$?
exit $R
