export P=${AIMO_X:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
[ -f "$P/infra/local.sh" ] && source "$P/infra/local.sh"
export AIMO_CACHE=${AIMO_CACHE:-$P/cache}
export PATH=$HOME/.cargo/bin:$HOME/.local/bin:$PATH
export PIP_CACHE_DIR=$AIMO_CACHE/pip UV_CACHE_DIR=$AIMO_CACHE/uv UV_PYTHON_INSTALL_DIR=$AIMO_CACHE/uv-python
export XDG_CACHE_HOME=$AIMO_CACHE/xdg TRITON_CACHE_DIR=$AIMO_CACHE/triton
export HF_HOME=${HF_HOME:-$P/hf-cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export TMPDIR=${AIMO_TMP:-$P/tmp}
export LOGS=${AIMO_LOGS:-$P/logs}
export EVAL_PY=${EVAL_PY:-$P/venv_eval/bin/python}
export VLLM_PY=${VLLM_PY:-$P/venv_vllm/bin/python}
export RUNS=${AIMO_RUNS:-$P/gen/runs} ACTS=${AIMO_ACTS:-$P/acts/out}
export CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false VLLM_GDN_PREFILL_TRITON=${VLLM_GDN_PREFILL_TRITON:-1}
mkdir -p "$AIMO_CACHE" "$TMPDIR" "$LOGS" "$HF_HOME"
