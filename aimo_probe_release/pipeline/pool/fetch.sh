#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p data && cd data
H=https://huggingface.co/datasets
curl -sL $H/AI-MO/aimo-validation-aime/resolve/main/data/train-00000-of-00001.parquet -o aime.parquet
curl -sL $H/KbsdJames/Omni-MATH/resolve/main/test.jsonl -o omni.jsonl
curl -sL $H/Hothan/OlympiadBench/resolve/main/OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet -o olymp.parquet
for c in algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus; do
  for s in train test; do curl -sL $H/EleutherAI/hendrycks_math/resolve/main/$c/$s-00000-of-00001.parquet -o math_${c}_$s.parquet; done
done
ls -la
