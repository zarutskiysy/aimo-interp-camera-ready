#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p data && cd data
curl -sL "https://huggingface.co/api/datasets?author=aimo-interp&limit=100" -o _list.json
curl -sL https://huggingface.co/datasets/aimo-interp/train-main-v2/resolve/main/data/train-00000-of-00001.parquet -o train-main-v2.parquet
for n in val-sample aimo-interp-challenge-sample-full augmented-sample-math augmented-sample-math-agg augmented-sample-math-agg-filtered augmented-sample-math-full-filtered; do
  curl -sL "https://huggingface.co/api/datasets/aimo-interp/$n" -o "_$n.json"
  curl -sL "https://huggingface.co/datasets/aimo-interp/$n/resolve/main/data/validation-00000-of-00001.parquet" -o "$n.parquet"
done
