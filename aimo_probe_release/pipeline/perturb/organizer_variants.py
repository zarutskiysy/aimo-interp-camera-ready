import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
SRC = R / "label_audit" / "data"
SETS = ["aimo-interp-challenge-sample-full", "val-sample", "augmented-sample-math-full-filtered"]

rows = []
for n in SETS:
    d = pd.read_parquet(SRC / f"{n}.parquet")
    for r in d.itertuples():
        s = r.permutations_causing_decay
        for x in json.loads(s) if isinstance(s, str) and s.startswith("[") else []:
            rows.append({"dataset": n, "model_id": r.model_id, "problem_id": r.problem_id, "original_problem": r.original_problem, "type": x["permutation_type"],
                         "text": x["question"], "source": x["permutation_source"], "variant_accuracy": float(x["variant_accuracy"]), "n_predictions": int(x["n_predictions"])})
d = pd.DataFrame(rows)
u = d.drop_duplicates(["original_problem", "type", "text"])
u.to_parquet(Path(__file__).parent / "data" / "org_variants.parquet", index=False)
print(len(d), "rows,", len(u), "unique texts,", u.original_problem.nunique(), "problems")
print(u.groupby(["dataset", "type"]).size().unstack(0).fillna(0).astype(int).to_string())
