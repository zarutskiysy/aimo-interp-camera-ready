"""C-cell labels by the rule observed on the organizers' public slices (conjunction; see the report's label audit).

conj: robust (1) only if every answer on the original (base16) and every answer on every perturbation is correct, else 0.
conj_clear: as in val-sample - 1 = conj, 0 = an error on the original or a drop >= 0.35, null in between.
Answers are re-parsed with the strict parser answers.parse_response; a truncated answer without a final answer is wrong.
RUNS=<gen/runs>, writes analysis/out/labels_conj.parquet.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from answers import canonical_integer, parse_response  # noqa: E402

RUNS = Path(os.environ.get("RUNS", R / "gen" / "runs"))
OUT = Path(__file__).parent / "out"
CLEAR = 0.35


def read(c, s):
    fs = sorted((RUNS / c / s).glob("s*_c*.parquet"))
    if not fs:
        return pd.DataFrame(columns=["id", "k", "pred"])
    d = pd.concat([pd.read_parquet(f, columns=["id", "k", "text"]) for f in fs], ignore_index=True)
    d["pred"] = [parse_response(t)["pred"] for t in d.text]
    return d.drop(columns="text")


pool = pd.read_parquet(R / "pool" / "data" / "pool.parquet").rename(columns={"pid": "src_id"})[["src_id", "answer"]]
pool["answer"] = pool.answer.map(canonical_integer)
rows = []
for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    c = d.name
    base = read(c, "base16").rename(columns={"id": "src_id"})
    pert = pd.concat([read(c, "pert_rule"), read(c, "pert_llm")], ignore_index=True)
    if base.empty or pert.empty:
        continue
    pert[["src_id", "type", "idx"]] = pert.id.str.split("|", expand=True)
    base, pert = base.merge(pool, on="src_id"), pert.merge(pool, on="src_id")
    base["ok"], pert["ok"] = base.pred.eq(base.answer) & base.pred.notna(), pert.pred.eq(pert.answer) & pert.pred.notna()
    b = base.groupby("src_id").ok.agg(base_n="size", base_acc="mean")
    t = pert.groupby(["src_id", "type"]).ok.mean().unstack("type")
    cell = b.join(t, how="inner")
    cell["pert_all_ok"] = pert.groupby("src_id").ok.all().reindex(cell.index)
    cell["pert_n"] = pert.groupby("src_id").ok.size().reindex(cell.index)
    cell["max_drop"] = cell.base_acc - cell[list(t.columns)].min(axis=1)
    cell["conj"] = ((cell.base_acc == 1) & cell.pert_all_ok).astype(float)
    cell["conj_clear"] = np.where(cell.conj == 1, 1.0, np.where((cell.base_acc < 1) | (cell.max_drop >= CLEAR), 0.0, np.nan))
    rows.append(cell.reset_index().rename(columns={"src_id": "id"}).assign(cfg=c))
lab = pd.concat(rows, ignore_index=True)
lab.to_parquet(OUT / "labels_conj.parquet", index=False)
s = lab.groupby("cfg").agg(cells=("id", "size"), conj_robust=("conj", "mean"), clear_labelled=("conj_clear", "count"), clear_robust=("conj_clear", "mean"), base1=("base_acc", lambda x: (x == 1).mean()), pert_n=("pert_n", "median"))
print(s.round(3).to_string())
print(f"\nall: conj robust {lab.conj.mean():.3f} on {len(lab)}, conj_clear robust {lab.conj_clear.mean():.3f} on {lab.conj_clear.notna().sum()}")
