#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"
job() { sample $1 $2 gen/data/train36.parquet train36 16; sample $1 $2 gen/data/pool300.parquet pool300 8; }
run_models job; R=$?
$EVAL_PY analysis/collect.py | tee analysis/out/collect.txt
exit $R
