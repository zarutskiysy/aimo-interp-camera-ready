import hashlib
from pathlib import Path

import pandas as pd

R = Path(__file__).parents[1]
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)
t = pd.read_parquet(R / "label_audit" / "data" / "train-main-v2.parquet")[["problem"]].drop_duplicates()
t["id"] = t.problem.map(lambda s: "train-" + hashlib.sha256(s.encode()).hexdigest()[:16])
t[["id", "problem"]].to_parquet(OUT / "train_problems.parquet", index=False)
p = pd.read_parquet(R / "pool" / "data" / "pool.parquet").rename(columns={"pid": "id"})
p[["id", "problem"]].to_parquet(OUT / "pool_problems.parquet", index=False)
print(len(t), "train problems,", len(p), "pool problems")
