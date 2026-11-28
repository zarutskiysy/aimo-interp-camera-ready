"""CPU smoke test from the snapshot alone (no GPU, no model download).

1. Out-of-fold p_logit of the shipped probes, recomputed from analysis/features_r1 (shipped layer/pooling only) with the
   same ridge and folds as export_probe.py, must match analysis/out/probe_cells.parquet (src == 'ours').
2. calib_conj.py's fit on probe_cells + labels_conj must reproduce the bundle's artifacts/meta.json.
Usage: python smoke/check_oof_and_calib.py   (run from the release root)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "pipeline" / "analysis"
pr = pd.read_parquet(A / "out" / "passrates.parquet")
pc = pd.read_parquet(A / "out" / "probe_cells.parquet")
ours = pc[pc.src == "ours"]
maxd = 0.0
for f in sorted((A / "features_r1").glob("*.npz")):
    c = f.stem
    z = np.load(f, allow_pickle=False)
    pp = pr[pr.set.isin(["pool300", "pool_extra"]) & (pr.model == c)].drop_duplicates("id")
    y = np.log((pp.k + 0.5) / (pp.n - pp.k + 0.5)).values
    X = z["X"][pd.Series(range(len(z["ids"])), index=z["ids"])[pp.id.values].values]
    oof = pd.Series(cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11))), X, y, cv=KFold(5, shuffle=True, random_state=1)), index=pp.id.values)
    o = ours[ours.cfg == c]
    d = float(np.abs(oof.reindex(o.id.values).values - o.p_logit.values).max())
    maxd = max(maxd, d)
    print(f"{c:26s} train problems {len(pp)}, C cells {len(o)}, max|OOF - probe_cells| {d:.2e}")
print(f"OOF max|d| {maxd:.2e}")

c = ours.merge(pd.read_parquet(A / "out" / "labels_conj.parquet")[["cfg", "id", "conj"]], on=["cfg", "id"]).dropna(subset=["conj"])
clf = LogisticRegression(C=1.0).fit(c[["p_logit"]], c.conj.astype(int))
ref = json.loads((ROOT / "bundles" / "main_076_fast" / "artifacts" / "meta.json").read_text())
got = {"coef": float(clf.coef_[0, 0]), "intercept": float(clf.intercept_[0]), "train_n": len(c), "train_prior": float(c.conj.mean())}
print("calibration", got)
print("bundle meta", ref)
dc, di = abs(got["coef"] - ref["coef"]), abs(got["intercept"] - ref["intercept"])
print(f"|d coef| {dc:.2e}, |d intercept| {di:.2e}, n {got['train_n']} vs {ref['train_n']}, prior {got['train_prior']:.4f} vs {ref['train_prior']:.4f}")
assert maxd < 1e-4 and dc < 1e-6 and di < 1e-6 and got["train_n"] == ref["train_n"]
print("OK")
