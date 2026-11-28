#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [ ! -x "$EVAL_PY" ]; then
  uv venv -q --python 3.12 "$(dirname "$(dirname "$EVAL_PY")")"
  uv pip install -q --python $EVAL_PY torch==2.12.1 --index-url https://download.pytorch.org/whl/${TORCH_CUDA:-cu126}
  uv pip install -q --python $EVAL_PY accelerate==1.13.0 huggingface-hub==1.22.0 joblib==1.5.3 pandas==3.0.3 safetensors==0.8.0 scikit-learn==1.8.0 tokenizers==0.22.2 transformers==5.13.0 kernels==0.15.2 pyarrow
fi
$EVAL_PY -c "import torch, transformers, sklearn; print('eval env', torch.__version__, torch.version.cuda, transformers.__version__, sklearn.__version__); assert torch.cuda.is_available(), 'CUDA not available in eval env'; torch.ones(2, device='cuda').sum().item()"
