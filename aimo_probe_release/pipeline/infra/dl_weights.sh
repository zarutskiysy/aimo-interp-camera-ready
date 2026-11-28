#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODELS=${MODELS:-"Qwen/Qwen3.5-4B Skywork/Skywork-OR1-Math-7B allenai/Olmo-3-7B-Think deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}
for m in $MODELS; do
  "$(dirname "$EVAL_PY")/hf" download "$m" --exclude "original/*" --exclude "metal/*"
  echo "done $m $(date +%T)"
done
du -sh "$HF_HUB_CACHE"
