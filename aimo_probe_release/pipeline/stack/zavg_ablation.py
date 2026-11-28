"""White-box ablation of the shipped ZAVG stack (CPU only, reads ablation/out only).
Each arm = LR(C=1) on the z-average of the listed pass-rate-ridge scores (a single score: LR on its z), fit on cells,
same CV as stack.py (5 problem-grouped folds x 10 seeds) and same holdout scoring (fit on all 1040 cells).
  ZAVG        WB (layer l_c) + TEXT        shipped (1023362 / 1023363)
  ZAVG_early  WB_early (layer 2) + TEXT    depth ablation of the WB component
  WB          WB only                      text component removed (= the 0.76 probe)
  TEXT        TEXT only                    WB component removed (= NoWB-text)
  CONST       per-config constant          configuration prior only
CIs: problem-cluster bootstrap (2000) of paired differences on cells; on holdouts over the 123 unique TM+DS cases
(TS is a subset of TM), clustered by problem."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

A = Path(__file__).resolve().parents[1] / "ablation/out"
OUT = Path(__file__).resolve().parent / "out"
SMALL = ["Qwen3.5-4B", "Skywork-OR1-Math-7B", "Olmo-3-7B-Think", "DeepSeek-R1-0528-Qwen3-8B"]
SRC = ["WB", "WB_early", "TEXT", "CONST"]
ARMS = {"ZAVG": ["WB", "TEXT"], "ZAVG_early": ["WB_early", "TEXT"], "WB": ["WB"], "TEXT": ["TEXT"], "CONST": ["CONST"]}
oof = pd.read_parquet(A / "oof.parquet")
cells = oof[oof.arm == "WB"][["cfg", "id", "y"]].reset_index(drop=True)
key = pd.MultiIndex.from_frame(cells[["cfg", "id"]])
Xc = np.c_[[oof[oof.arm == a].set_index(["cfg", "id"]).loc[key].p_logit.values for a in SRC]].T
yc, gid = cells.y.values, cells.id.values
hs = pd.read_parquet(A / "holdout_scores.parquet")
hw = hs.pivot_table(index=["holdout", "case", "aid", "cfg", "y"], columns="arm", values="p_logit").reset_index()
Xh, yh = hw[SRC].values, hw.y.values


def fit(arm, X, y):
    cols = [SRC.index(a) for a in ARMS[arm]]
    mu, sd = X[:, cols].mean(0), X[:, cols].std(0)
    f = lambda Z: ((Z[:, cols] - mu) / sd).mean(1, keepdims=True)
    clf = LogisticRegression(C=1.0).fit(f(X), y)
    return lambda Z: clf.decision_function(f(Z))


# ---------------- grouped CV on cells
uid = np.unique(gid); S = {a: np.zeros((10, len(yc))) for a in ARMS}
for si in range(10):
    perm = dict(zip(uid, np.random.RandomState(si).permutation(len(uid))))
    grp = np.array([perm[x] for x in gid]) % 5
    for k in range(5):
        tr, te = grp != k, grp == k
        for a in ARMS:
            S[a][si, te] = fit(a, Xc[tr], yc[tr])(Xc[te])
corr = {a: ((S[a] >= 0) == yc).mean(0) for a in ARMS}; msc = {a: S[a].mean(0) for a in ARMS}
rng = np.random.RandomState(0); idx = {p: np.where(gid == p)[0] for p in uid}
boots = [np.concatenate([idx[p] for p in rng.choice(uid, len(uid))]) for _ in range(2000)]
res = {"cv": [], "cv_diff": [], "holdout": [], "holdout_diff": []}
for t, mask in [("Main", np.ones(len(yc), bool)), ("Small", cells.cfg.isin(SMALL).values)]:
    for a in ARMS:
        res["cv"].append({"track": t, "arm": a, "acc": float(np.mean([((s >= 0) == yc)[mask].mean() for s in S[a]])),
                          "auroc": float(np.mean([roc_auc_score(yc[mask], s[mask]) for s in S[a]])), "pos": float((S[a][:, mask] >= 0).mean())})
    for a, b in [("ZAVG", "TEXT"), ("ZAVG", "WB"), ("ZAVG", "ZAVG_early"), ("WB", "TEXT")]:
        da, du = [], []
        for bi in boots:
            bi = bi[mask[bi]]
            da.append(corr[a][bi].mean() - corr[b][bi].mean()); du.append(roc_auc_score(yc[bi], msc[a][bi]) - roc_auc_score(yc[bi], msc[b][bi]))
        res["cv_diff"].append({"track": t, "diff": f"{a}-{b}", "dacc": float(corr[a][mask].mean() - corr[b][mask].mean()),
                               "dacc_ci": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
                               "dauc": float(roc_auc_score(yc[mask], msc[a][mask]) - roc_auc_score(yc[mask], msc[b][mask])),
                               "dauc_ci": [float(np.percentile(du, 2.5)), float(np.percentile(du, 97.5))]})

# ---------------- holdouts (fit on all cells)
dec = {a: fit(a, Xc, yc)(Xh) for a in ARMS}
ok = {a: ((dec[a] >= 0) == yh).astype(int) for a in ARMS}
for a in ARMS:
    r = {"arm": a}
    for k in ["TM", "TS", "DS"]:
        m = hw.holdout.values == k
        r[k] = int(ok[a][m].sum()); r[k + "_pos"] = float((dec[a][m] >= 0).mean())
        r[k + "_auc"] = float(roc_auc_score(yh[m], dec[a][m])) if a != "CONST" or len(np.unique(dec[a][m])) > 1 else 0.5
    res["holdout"].append(r)
u = np.isin(hw.holdout.values, ["TM", "DS"])
grp = (hw.holdout + "|" + hw.aid).values[u]; ug = np.unique(grp); ix = {g: np.where(grp == g)[0] for g in ug}
rb = np.random.RandomState(1); B = [np.concatenate([ix[g] for g in rb.choice(ug, len(ug))]) for _ in range(2000)]
for a, b in [("ZAVG", "TEXT"), ("ZAVG", "WB"), ("ZAVG", "ZAVG_early"), ("WB", "TEXT")]:
    d = ok[a][u] - ok[b][u]; bs = np.array([d[x].sum() for x in B])
    res["holdout_diff"].append({"diff": f"{a}-{b}", "n": int(u.sum()), "d": int(d.sum()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]})

pd.set_option("display.width", 200)
for k, v in res.items():
    print(k); print(pd.DataFrame(v).round(3).to_string())
json.dump(res, open(OUT / "zavg_ablation.json", "w"), indent=1)
