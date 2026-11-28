import os
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).parents[1]
RUNS = Path(os.environ.get("RUNS", P / "gen" / "runs"))
OUT = Path(__file__).parent / "out"


def save(d, f):
    # via a temp file: the other track may read this file at the same moment
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp")
    d.to_parquet(tmp, index=False)
    os.replace(tmp, f)

OUT.mkdir(exist_ok=True)

frames = []
for f in sorted(RUNS.glob("*/*/s*_c*.parquet")):
    if f.parts[-2] not in ("train36", "pool300", "pool_extra"):
        continue
    d = pd.read_parquet(f, columns=["id", "k", "len", "trunc", "pred"])
    frames.append(d.assign(model=f.parts[-3], set=f.parts[-2]))
frozen = P / "analysis" / "data" / "samples_d7.parquet"
if frozen.exists():
    frames.append(pd.read_parquet(frozen))
s = pd.concat(frames, ignore_index=True).drop_duplicates(["model", "set", "id", "k"])
save(s, OUT / "samples.parquet")

pool = pd.read_parquet(P / "pool" / "data" / "pool.parquet")[["pid", "answer"]].rename(columns={"pid": "id"})
sp = s[s.set.isin(["pool300", "pool_extra"])].merge(pool, on="id")
sp["correct"] = sp.pred == sp.answer

st = s[s.set == "train36"].copy()
rows = []
for (m, i), g in st.groupby(["model", "id"]):
    other = st[(st.id == i) & (st.model != m) & st.pred.notna()].pred
    cons, share = (other.mode().iloc[0], (other == other.mode().iloc[0]).sum() / max(1, (st[(st.id == i) & (st.model != m)]).shape[0])) if len(other) else (np.nan, 0.0)
    rows.append({"model": m, "id": i, "cons": cons, "cons_share": share, "cons_models": st[(st.id == i) & (st.model != m)].model.nunique()})
cons = pd.DataFrame(rows)
gold_f = P / "analysis" / "data" / "train_gold.parquet"
if gold_f.exists():
    gold = pd.read_parquet(gold_f).set_index("id").gold
    cons["cons"] = cons.id.map(gold).fillna(cons.cons)
st = st.merge(cons, on=["model", "id"])
st["correct"] = st.pred == st.cons

agg = lambda d: d.groupby(["model", "set", "id"]).agg(n=("k", "size"), k=("correct", "sum"), trunc=("trunc", "mean"), len_mean=("len", "mean")).reset_index()
pr = pd.concat([agg(sp), agg(st).merge(cons, on=["model", "id"])], ignore_index=True)
pr["p"] = pr.k / pr.n
save(pr, OUT / "passrates.parquet")
print(pr.groupby(["set", "model"]).agg(problems=("id", "size"), p_mean=("p", "mean"), trunc=("trunc", "mean"), len=("len_mean", "mean")).round(3).to_string())
t = pr[pr.set == "train36"]
if len(t):
    print("\ntrain consensus share (leave-one-model-out): median", round(t.cons_share.median(), 3), "| problems with share < 0.5:", t[t.cons_share < 0.5].id.nunique(), "of", t.id.nunique())
