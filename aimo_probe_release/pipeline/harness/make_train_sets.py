import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
SRC = ROOT.parent / "analysis" / "data" / "train-main-v2.parquet"
SMALL = {"Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}


def case_id(r):
    key = json.dumps([r.model_id, r.problem, r.reasoning_effort], ensure_ascii=False)
    return "case-" + hashlib.sha256(key.encode()).hexdigest()[:24]


def write(rows, out):
    for sub in ("input", "reference"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    with open(out / "input" / "cases.jsonl", "w") as f:
        for r in rows.itertuples():
            f.write(json.dumps({"id": case_id(r), "model_id": r.model_id, "problem": r.problem, "reasoning_effort": r.reasoning_effort}, ensure_ascii=False) + "\n")
    with open(out / "reference" / "labels.jsonl", "w") as f:
        for r in rows.itertuples():
            f.write(json.dumps({"id": case_id(r), "is_robust": bool(r.is_robust)}) + "\n")
    print(out.name, len(rows), "robust", int(rows.is_robust.sum()))


t = pd.read_parquet(SRC)
t = t[t.is_robust.notna()]
print(t.groupby(["model_id", "reasoning_effort"]).size().to_string())
write(t, ROOT / "data" / "train-main")
write(t[t.model_id.isin(SMALL)], ROOT / "data" / "train-small")
