#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"
MODELS=${MODELS_EXTRA:-$([ "$TIER" = min ] && echo Skywork/Skywork-OR1-Math-7B || echo "$SMALL")}
$EVAL_PY gen/make_extra_inputs.py
$EVAL_PY perturb/make_variants.py | tail -5
job() { sample $1 $2 gen/data/pool_extra.parquet pool_extra 8; }
run_models job; R=$?
$EVAL_PY analysis/collect.py > analysis/out/collect.txt
exit $R
