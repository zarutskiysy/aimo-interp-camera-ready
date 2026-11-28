#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"
$EVAL_PY -c "
import pandas as pd
fs = ['gen/data/train36.parquet', 'gen/data/pool300.parquet', 'gen/data/pool_extra.parquet']
import os
o = pd.read_parquet('perturb/data/org_variants.parquet')
o = o[o.dataset == 'aimo-interp-challenge-sample-full'].drop_duplicates('problem_id')
o = pd.DataFrame({'id': 'aimo2-' + o.problem_id.astype(str), 'problem': o.original_problem})
pd.concat([pd.read_parquet(f)[['id', 'problem']] for f in fs if os.path.exists(f)] + [o]).to_parquet('perturb/data/llm_input.parquet', index=False)
"
CUDA_VISIBLE_DEVICES=$(phys "${GPU_LIST[0]}") $VLLM_PY perturb/llm_perturb.py --model ${LLM_MODEL:-openai/gpt-oss-120b} --tp ${TP:-2} --effort ${LLM_EFFORT:-low} --input perturb/data/llm_input.parquet --out perturb/data/llm_variants.parquet > $LOGS/llm_perturb.log 2>&1 || { echo "FAILED llm_perturb, see $LOGS/llm_perturb.log"; tail -5 $LOGS/llm_perturb.log; exit 1; }
$EVAL_PY -c "import pandas as pd; d = pd.read_parquet('perturb/data/llm_variants.parquet'); print(d.groupby('type').keep.agg(['size', 'mean']))"
