import os
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from common import ORDER, TIERS

OUT = Path(__file__).parent / "data"
t = TIERS[os.environ.get("TIER", "rec")]
n = int(os.environ.get("N_EXTRA", t["extra_n"]))
p = pd.read_parquet(R / "pool" / "data" / "pool.parquet").rename(columns={"pid": "id"})
used = set(pd.read_parquet(OUT / "pool300.parquet").id)
d = p.meta.str.extract(r" d([\d.]+)$")[0].astype(float)
p = p[~p.id.isin(used) & ((p.source != "omni") | (d >= 5))]
p = p.assign(o=p.source.map(ORDER[t["extra_order"]])).sample(frac=1, random_state=1).sort_values("o", kind="stable").head(n)
runs = Path(os.environ.get("RUNS", R / "gen" / "runs"))
if (OUT / "pool_extra.parquet").exists() and any(runs.glob("*/pool_extra/s*_c*.parquet")):
    sys.exit(print("pool_extra уже считается, вход не меняю") or 0)
p[["id", "problem", "answer", "source", "meta"]].to_parquet(OUT / "pool_extra.parquet", index=False)
print(len(p), "extra problems", p.source.value_counts().to_dict())
