"""Calibration p_logit -> is_robust on our C cells with conjunction labels (labels_conj.py).

The organizers' validation is labelled by conjunction (robust only if all answers on the original and on all perturbations are correct);
its robust share is ~37% (public val-sample 9/24), ours under conj is ~36-44%, so no shift to 50/50.
Inputs: out/probe_cells.parquet (out-of-fold p_logit, export_probe.py), out/labels_conj.parquet. Writes meta.json to ART_OUT.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

P = Path(__file__).parent
OUT = Path(os.environ.get("ART_OUT", P.parents[1] / "submission" / "artifacts"))
LABEL = os.environ.get("LABEL", "conj")
pc = pd.read_parquet(P / "out" / "probe_cells.parquet")
c = pc[pc.src == "ours"].merge(pd.read_parquet(P / "out" / "labels_conj.parquet")[["cfg", "id", LABEL]], on=["cfg", "id"]).dropna(subset=[LABEL])
y = c[LABEL].astype(int)
clf = LogisticRegression(C=1.0).fit(c[["p_logit"]], y)
pred = clf.decision_function(c[["p_logit"]]) >= 0
meta = {"coef": float(clf.coef_[0, 0]), "intercept": float(clf.intercept_[0]), "prior_shift": 0.0, "train_n": int(len(c)), "train_prior": float(y.mean()), "calib": f"ours_{LABEL}"}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print(f"{LABEL}: n {len(c)}, robust {y.mean():.3f}, AUROC {roc_auc_score(y, c.p_logit):.3f}, in-sample acc {(pred == y).mean():.3f}, predicted robust {pred.mean():.3f}")
off = pc[pc.src == "official"]
po = clf.decision_function(off[["p_logit"]]) >= 0
print(f"official train (card rule, другая разметка): predicted robust {po.mean():.3f}, acc {(po == off.y).mean():.3f}, always True {off.y.mean():.3f}")
print(meta)
