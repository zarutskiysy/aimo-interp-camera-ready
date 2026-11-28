import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from common import ORDER, TIERS, cfg
import os

OUT = Path(__file__).parent / "data"
RUNS = Path(os.environ.get("RUNS", R / "gen" / "runs"))
RULE = ("rename", "typos", "distract")
TIER = TIERS[os.environ.get("TIER", "rec")]
COUNTS = TIER["c"]
COST = ORDER[TIER["c_order"]]

ap = argparse.ArgumentParser()
ap.add_argument("--cfgs", default=",".join(COUNTS))
ap.add_argument("--pmin", type=float, default=0.6)
ap.add_argument("--variants", type=int, default=4)
a = ap.parse_args()

pr = pd.read_parquet(R / "analysis" / "out" / "passrates.parquet")
pool = pd.read_parquet(R / "pool" / "data" / "pool.parquet").rename(columns={"pid": "id"})[["id", "problem", "source"]]
train = pd.read_parquet(R / "gen" / "data" / "train36.parquet")[["id", "problem"]]
var = pd.read_parquet(R / "perturb" / "data" / "variants.parquet")
var = var[var.ok & var.type.isin(RULE) & (var.idx < a.variants)]
llm_f = R / "perturb" / "data" / "llm_variants.parquet"
llm = pd.read_parquet(llm_f) if llm_f.exists() else pd.DataFrame(columns=["id", "type", "idx", "text", "keep"])
llm = llm[llm.keep.astype(bool)]
tr = pd.read_parquet(R / "analysis" / "data" / "train-main-v2.parquet")
tr = tr.assign(cfg=[cfg(m, e) for m, e in zip(tr.model_id, tr.reasoning_effort)], id=tr.problem.map(lambda s: "train-" + hashlib.sha256(s.encode()).hexdigest()[:16]))


def expand(v, ids, split):
    v = v[v.id.isin(ids)]
    key = v.id.astype(str) + "|" + v.type.astype(str) + "|" + v.idx.astype(int).astype(str)
    return pd.DataFrame({"id": key.values, "problem": v.text.values, "src_id": v.id.values, "type": v.type.values, "split": split})


for c in a.cfgs.split(","):
    n = COUNTS.get(c, 60)
    cand = pr[pr.set.isin(["pool300", "pool_extra"]) & (pr.model == c) & (pr.p >= a.pmin)].merge(pool, on="id")
    pick = cand.assign(cost=cand.source.map(COST)).sample(frac=1, random_state=0).sort_values("cost", kind="stable").head(n)
    a_ids = tr[tr.cfg == c].id.unique()
    d = OUT / c
    d.mkdir(parents=True, exist_ok=True)
    rule = pd.concat([expand(var, pick.id, "C"), expand(var, a_ids, "A")], ignore_index=True)
    lv = pd.concat([expand(llm, pick.id, "C"), expand(llm, a_ids, "A")], ignore_index=True)
    base = pick[["id", "problem"]].assign(src_id=pick.id, type="base", split="C")
    for name, x in [("pert_rule", rule), ("pert_llm", lv), ("base16", base)]:
        # if answer chunks already exist for this set, keep the input unchanged, otherwise chunks would no longer match rows
        if (d / f"{name}.parquet").exists() and any((RUNS / c / name).glob("s*_c*.parquet")):
            print(f"{c}: {name} уже считается, вход не меняю")
            continue
        x.to_parquet(d / f"{name}.parquet", index=False)
    print(f"{c}: C {len(pick)}/{n} (candidates {len(cand)}) {pick.source.value_counts().to_dict()} | A {len(a_ids)} | rule {len(rule)} llm {len(lv)} base {len(base)}")
