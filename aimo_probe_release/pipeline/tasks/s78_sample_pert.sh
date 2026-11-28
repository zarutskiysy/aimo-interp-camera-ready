#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"
CFGS=$(for m in $MODELS; do printf "%s," "$(cfg $m)"; done)
$EVAL_PY gen/make_c_inputs.py --cfgs ${CFGS%,}
job() {
  local d=gen/data/$(cfg $1)
  sample $1 $2 $d/pert_rule.parquet pert_rule 3
  sample $1 $2 $d/pert_llm.parquet pert_llm 5
  sample $1 $2 $d/base16.parquet base16 16 1
}
run_models job; R=$?
$EVAL_PY analysis/collect.py > analysis/out/collect.txt
$EVAL_PY analysis/labels.py | tee analysis/out/labels.txt
exit $R
