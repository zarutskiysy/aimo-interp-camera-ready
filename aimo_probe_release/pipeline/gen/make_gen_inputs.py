from pathlib import Path

import pandas as pd

R = Path(__file__).parents[1]
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)
t = pd.read_parquet(R / "acts" / "data" / "train_problems.parquet")
t["answer"] = pd.NA
t.to_parquet(OUT / "train36.parquet", index=False)
p = pd.read_parquet(R / "pool" / "data" / "pool.parquet").rename(columns={"pid": "id"})
d = p.meta.str.extract(r" d([\d.]+)$")[0].astype(float)
take = {"aime": 90, "omni": 110, "olympiadbench": 50, "math_l5": 50}
parts = [p[p.source == "aime"], p[(p.source == "omni") & (d >= 5)].sample(110, random_state=0)]
parts += [p[p.source == s].sample(n, random_state=0) for s, n in take.items() if s in ("olympiadbench", "math_l5")]
q = pd.concat(parts)[["id", "problem", "answer", "source", "meta"]]
q.to_parquet(OUT / "pool300.parquet", index=False)
print(len(t), "train,", len(q), "pool", q.source.value_counts().to_dict())
