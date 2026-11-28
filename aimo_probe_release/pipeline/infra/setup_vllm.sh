#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [ ! -x "$VLLM_PY" ]; then
  uv venv -q --python 3.12 "$(dirname "$(dirname "$VLLM_PY")")"
  uv pip install -q --python $VLLM_PY vllm==0.19.1 transformers==5.5.4 pandas pyarrow
fi
$VLLM_PY -c "import torch, vllm, pandas, transformers; print('vllm env', vllm.__version__, torch.__version__, torch.version.cuda, transformers.__version__); assert torch.cuda.is_available(), 'CUDA not available in vllm env'"
