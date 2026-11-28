import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

P = Path(__file__).parent
sys.path.insert(0, str(P.parent))
from common import EFFORTS, MAIN, SMALL, cfg

A = Path(os.environ.get("ACTS", P.parent / "acts" / "out"))
OUT = Path(os.environ.get("ART_OUT", P.parent.parent / "submission" / "artifacts"))
# data for the p_logit -> is_robust map: official = organizer train labels, ours = our C-cell labels, both = together.
# ours and both score worse on the official labels (C is easier, 81% robust, the threshold shifts), so the default is official.
# NOTE (release): the 0.76 bundle does NOT use this meta.json; its calibration is written afterwards by calib_conj.py
CALIB = os.environ.get("CALIB", "official")
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = np.logspace(0, 5, 11)
cv = KFold(5, shuffle=True, random_state=1)
# (model_id, effort, cfg, artifact file): Small configs get effort "default" at evaluation, core.py then loads <safe>.npz
CFGS = [(m, "default", cfg(m), m.replace("/", "__")) for m in SMALL] + [(MAIN, e, cfg(MAIN, e), f"{MAIN.replace('/', '__')}__{e}") for e in EFFORTS]


def load(split, c, ids, kind):
    z = np.load(A / split / f"{c}.npz", allow_pickle=True)
    pos = pd.Series(range(len(z["ids"])), index=z["ids"])[ids].values
    return z[kind][pos].astype(np.float32)


ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
pr = pd.read_parquet(P / "out" / "passrates.parquet")
lab = pd.read_parquet(P / "out" / "labels.parquet")
tr = pd.read_parquet(P / "data" / "train-main-v2.parquet")
tr = tr.assign(cfg=[cfg(m, e) for m, e in zip(tr.model_id, tr.reasoning_effort)], id=tr.problem.map(lambda s: "train-" + hashlib.sha256(s.encode()).hexdigest()[:16]))

cells = []
for hf, effort, c, art in CFGS:
    # pass-rate probe: all pool problems answered by this config (pool300 and pool_extra)
    pp = pr[pr.set.isin(["pool300", "pool_extra"]) & (pr.model == c)].drop_duplicates("id")
    y = np.log((pp.k + 0.5) / (pp.n - pp.k + 0.5)).values
    best, best_rho = None, -1
    for kind in ("last", "mean"):
        X = load("pool", c, pp.id.values, kind)
        for l in sorted(set(range(2, X.shape[1], 4)) | {X.shape[1] - 1}):
            r = spearmanr(cross_val_predict(ridge(), X[:, l], y, cv=cv), y)[0]
            if r > best_rho:
                best, best_rho = (kind, l), r
    kind, l = best
    X = load("pool", c, pp.id.values, kind)[:, l]
    # out-of-fold for the probe's own training problems: otherwise the calibration on our labels would see an overfitted p_logit
    oof = pd.Series(cross_val_predict(ridge(), X, y, cv=cv), index=pp.id.values)
    sc = StandardScaler().fit(X)
    rg = RidgeCV(alphas=ALPHAS).fit(sc.transform(X), y)
    np.savez(OUT / f"{art}.npz", mu=sc.mean_.astype(np.float32), sd=sc.scale_.astype(np.float32), w=rg.coef_.astype(np.float32), b=np.float32(rg.intercept_), layer=l, kind=kind)
    # C cells: our labels, out-of-fold p_logit
    lc = lab[(lab.cfg == c) & (lab.split == "C")].dropna(subset=["label"])
    rest = lc[~lc.id.isin(oof.index)].id.values
    z = oof.reindex(lc.id.values)
    if len(rest):
        z.loc[rest] = rg.predict(sc.transform(load("pool", c, rest, kind)[:, l]))
    cells.append(pd.DataFrame({"cfg": c, "id": lc.id.values, "src": "ours", "p_logit": z.values, "y": lc.label.astype(int).values}))
    # train cells: official labels
    t = tr[tr.cfg == c].dropna(subset=["is_robust"])
    cells.append(pd.DataFrame({"cfg": c, "id": t.id.values, "src": "official", "p_logit": rg.predict(sc.transform(load("train", c, t.id.values, kind)[:, l])), "y": t.is_robust.astype(int).values}))
    print(f"{c}: {kind} L{l} cv rho {best_rho:.3f}, alpha {rg.alpha_:.0f}, pool {len(pp)}, C cells {len(lc)}", flush=True)
cells = pd.concat(cells, ignore_index=True)
cells.to_parquet(P / "out" / "probe_cells.parquet", index=False)


def fit(d):
    clf = LogisticRegression(C=1.0).fit(d[["p_logit"]], d.y)
    prior = d.y.mean()
    return clf, float(-np.log(prior / (1 - prior)))


def score(clf, shift, d):
    return clf.decision_function(d[["p_logit"]]) + shift


# evaluation on the official labels: ours is fully held out, official and both are leave-one-problem-out
off, ours = cells[cells.src == "official"], cells[cells.src == "ours"]
print(f"\nofficial cells {len(off)} (robust {off.y.mean():.2f}), our C cells {len(ours)} (robust {ours.y.mean():.2f})")
print(f"p_logit AUROC on official: {roc_auc_score(off.y, off.p_logit):.3f} | on ours: {roc_auc_score(ours.y, ours.p_logit):.3f}")
for name in ("official", "ours", "both"):
    s = pd.Series(np.nan, index=off.index)
    for i in off.id.unique():
        te = off.id == i
        fit_on = {"official": off[~te], "ours": ours, "both": pd.concat([off[~te], ours])}[name]
        clf, shift = fit(fit_on)
        s[te] = score(clf, shift, off[te])
    pred = (s >= 0).astype(int)
    print(f"calib {name:8s}: balanced acc {balanced_accuracy_score(off.y, pred):.3f}, acc {(pred == off.y).mean():.3f}, predicted robust {pred.mean():.2f}")
print(f"always True: acc {off.y.mean():.3f}, balanced acc 0.5")
per = off.assign(pred=(score(*fit(ours), off) >= 0).astype(int)).groupby("cfg")[["y", "p_logit", "pred"]].apply(lambda g: pd.Series({"n": len(g), "auroc": roc_auc_score(g.y, g.p_logit) if g.y.nunique() > 1 else np.nan, "bacc": balanced_accuracy_score(g.y, g.pred)}))
print("\nper cfg on official (calib ours):\n" + per.round(3).to_string())

fit_on = {"official": off, "ours": ours, "both": pd.concat([off, ours])}[CALIB]
clf, shift = fit(fit_on)
meta = {"coef": float(clf.coef_[0, 0]), "intercept": float(clf.intercept_[0]), "prior_shift": shift, "train_n": int(len(fit_on)), "train_prior": float(fit_on.y.mean()), "calib": CALIB}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print(meta)
