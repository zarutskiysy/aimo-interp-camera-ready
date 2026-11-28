import os
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from common import cfg

RUNS = Path(os.environ.get("RUNS", R / "gen" / "runs"))
OUT = Path(__file__).parent / "out"


def save(d, f):
    # via a temp file: the other track may read this file at the same moment
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp")
    d.to_parquet(tmp, index=False)
    os.replace(tmp, f)

LO, HI = 0.10, 0.25


def read(c, s):
    fs = sorted((RUNS / c / s).glob("s*_c*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=["id", "k", "trunc", "pred"]) for f in fs], ignore_index=True) if fs else pd.DataFrame(columns=["id", "k", "trunc", "pred"])


pool = pd.read_parquet(R / "pool" / "data" / "pool.parquet").rename(columns={"pid": "id"})[["id", "answer"]]
pr = pd.read_parquet(OUT / "passrates.parquet")
cons = pr[pr.set == "train36"][["model", "id", "cons"]].rename(columns={"cons": "answer"})
tr = pd.read_parquet(Path(__file__).parent / "data" / "train-main-v2.parquet")
tr = tr.assign(cfg=[cfg(m, e) for m, e in zip(tr.model_id, tr.reasoning_effort)], id=tr.problem.map(lambda s: "train-" + hashlib.sha256(s.encode()).hexdigest()[:16]))

rows = []
for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    c = d.name
    pert = pd.concat([read(c, "pert_rule"), read(c, "pert_llm")], ignore_index=True)
    if pert.empty:
        continue
    pert[["src_id", "type", "idx"]] = pert.id.str.split("|", expand=True)
    smp = pd.read_parquet(OUT / "samples.parquet")
    base = pd.concat([read(c, "base16"), smp[(smp.model == c) & (smp.set == "train36")][["id", "k", "trunc", "pred"]]], ignore_index=True)
    base["src_id"] = base.id
    ans = pd.concat([pool, cons[cons.model == c][["id", "answer"]]], ignore_index=True).drop_duplicates("id")
    pert = pert.merge(ans.rename(columns={"id": "src_id"}), on="src_id", how="left")
    base = base.merge(ans.rename(columns={"id": "src_id"}), on="src_id", how="left")
    pert["ok"], base["ok"] = pert.pred == pert.answer, base.pred == base.answer
    b = base.groupby("src_id").agg(base_n=("ok", "size"), base_acc=("ok", "mean"))
    t = pert.groupby(["src_id", "type"]).ok.agg(["size", "mean"]).unstack("type")
    acc = t["mean"]
    cell = b.join(acc, how="inner")
    types = list(acc.columns)
    cell["max_drop"] = cell.base_acc - cell[types].min(axis=1)
    cell["worst_type"] = cell[types].idxmin(axis=1)
    cell["label"] = np.where(cell.max_drop <= LO, 1.0, np.where(cell.max_drop >= HI, 0.0, np.nan))
    cell["n_types"] = cell[types].notna().sum(axis=1)
    rows.append(cell.reset_index().rename(columns={"src_id": "id"}).assign(cfg=c))
lab = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
if lab.empty:
    sys.exit("no perturbed runs yet")
lab["split"] = np.where(lab.id.str.startswith("train-"), "A", "C")
save(lab, OUT / "labels.parquet")
print(lab.groupby(["cfg", "split"]).agg(cells=("id", "size"), robust=("label", lambda x: (x == 1).sum()), nonrobust=("label", lambda x: (x == 0).sum()), null=("label", lambda x: x.isna().sum()), base=("base_acc", "mean"), drop=("max_drop", "mean")).round(3).to_string())
a = lab[lab.split == "A"].merge(tr[["cfg", "id", "is_robust", "max_drop"]].rename(columns={"max_drop": "off_drop"}), on=["cfg", "id"])
if len(a):
    both = a.dropna(subset=["label", "is_robust"])
    print(f"\nA vs official: cells {len(a)}, spearman max_drop {a[['max_drop', 'off_drop']].corr('spearman').iloc[0, 1]:.3f}, label agreement {(both.label == both.is_robust.astype(float)).mean():.3f} on {len(both)}")
