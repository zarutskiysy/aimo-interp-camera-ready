"""Stack WB and TEXT pass-rate-ridge scores (CPU only, reads ablation/out only).
Inputs: OOF p_logit (WB, TEXT) on the 1040 conj cells; full-refit p_logit on TM/TS/DS holdouts.
Arms (all fit on cells only):
  WB      LR(C=1) on p_WB (the shipped calibration)
  TEXT    LR(C=1) on p_TEXT
  STK2    LR(C=1) on z[p_WB, p_TEXT]
  STK3    LR(C=1) on z[p_WB, p_TEXT, p_WB*p_TEXT]
  STKN    nested choice STK2 vs STK3 by inner problem-grouped CV log-loss
  ZAVG    LR(C=1) on (z p_WB + z p_TEXT)/2
  SHIFT   WB calibrated logit (fit, then frozen) + g*z p_TEXT + d   (TEXT only shifts the threshold)
  SHIFTD  same, one-sided: g*min(0, z p_TEXT) (TEXT can only raise the threshold)
z = standardisation with train-fold mean/sd. CV = 5 problem-grouped folds x 10 seeds (as ablation.py)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss

A = Path(__file__).resolve().parents[1] / "ablation/out"
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
SMALL = ["Qwen3.5-4B", "Skywork-OR1-Math-7B", "Olmo-3-7B-Think", "DeepSeek-R1-0528-Qwen3-8B"]
oof = pd.read_parquet(A / "oof.parquet")
cells = oof[oof.arm == "WB"][["cfg", "id", "y"]].reset_index(drop=True)
P = {a: oof[oof.arm == a].set_index(["cfg", "id"]).loc[pd.MultiIndex.from_frame(cells[["cfg", "id"]])].p_logit.values for a in ["WB", "TEXT"]}
Xc, yc, gid = np.c_[P["WB"], P["TEXT"]], cells.y.values, cells.id.values
hs = pd.read_parquet(A / "holdout_scores.parquet")
hw = hs.pivot_table(index=["holdout", "case", "aid", "cfg", "y"], columns="arm", values="p_logit").reset_index()
Xh, yh = hw[["WB", "TEXT"]].values, hw.y.values


class M:
    def __init__(s, arm): s.arm = arm
    def feats(s, X):
        z = (X - s.mu) / s.sd
        return {"WB": z[:, :1], "TEXT": z[:, 1:], "STK2": z, "STK3": np.c_[z, z[:, 0] * z[:, 1]], "ZAVG": z.mean(1, keepdims=True)}[s.arm]
    def fit(s, X, y, g=None):
        s.mu, s.sd = X.mean(0), X.std(0)
        if s.arm == "STKN":  # nested: pick STK2/STK3 by inner grouped CV
            u = np.unique(g); perm = dict(zip(u, np.random.RandomState(7).permutation(len(u))))
            f = np.array([perm[x] for x in g]) % 5
            ll = {}
            for a in ["STK2", "STK3"]:
                pr = np.zeros(len(y))
                for k in range(5):
                    pr[f == k] = M(a).fit(X[f != k], y[f != k]).proba(X[f == k])
                ll[a] = log_loss(y, pr)
            s.pick = min(ll, key=ll.get); s.inner = M(s.pick).fit(X, y); return s
        if s.arm in ("SHIFT", "SHIFTD"):
            s.wb = M("WB").fit(X, y)
            off = s.wb.dec(X); t = s.tf(X)
            def nll(p):
                z = off + p[0] * t + p[1]
                return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * p[0] ** 2 / len(y)
            s.g, s.d = minimize(nll, [0.0, 0.0], method="BFGS").x; return s
        s.clf = LogisticRegression(C=1.0).fit(s.feats(X), y); return s
    def tf(s, X):
        z = (X[:, 1] - s.mu[1]) / s.sd[1]
        return np.minimum(0, z) if s.arm == "SHIFTD" else z
    def dec(s, X):
        if s.arm == "STKN": return s.inner.dec(X)
        if s.arm in ("SHIFT", "SHIFTD"): return s.wb.dec(X) + s.g * s.tf(X) + s.d
        return s.clf.decision_function(s.feats(X))
    def proba(s, X): return 1 / (1 + np.exp(-s.dec(X)))


ARMS = ["WB", "TEXT", "STK2", "STK3", "STKN", "ZAVG", "SHIFT", "SHIFTD"]
# ---------------- (1) problem-grouped CV, 10 seeds
uid = np.unique(gid); S = {a: np.zeros((10, len(yc))) for a in ARMS}; picks = []
for si in range(10):
    perm = dict(zip(uid, np.random.RandomState(si).permutation(len(uid))))
    grp = np.array([perm[x] for x in gid]) % 5
    for k in range(5):
        tr, te = grp != k, grp == k
        for a in ARMS:
            m = M(a).fit(Xc[tr], yc[tr], gid[tr]); S[a][si, te] = m.dec(Xc[te])
            if a == "STKN": picks.append(m.pick)
wbS = S["WB"]
corr = {a: ((S[a] >= 0) == yc).mean(0) for a in ARMS}; msc = {a: S[a].mean(0) for a in ARMS}
rng = np.random.RandomState(0); idx = {p: np.where(gid == p)[0] for p in uid}
boots = [np.concatenate([idx[p] for p in rng.choice(uid, len(uid))]) for _ in range(2000)]
cv = []
for t, mask in [("Main", np.ones(len(yc), bool)), ("Small", cells.cfg.isin(SMALL).values)]:
    for a in ARMS:
        r = {"track": t, "arm": a, "n": int(mask.sum()), "acc": float(np.mean([((s >= 0) == yc)[mask].mean() for s in S[a]])),
             "auroc": float(np.mean([roc_auc_score(yc[mask], s[mask]) for s in S[a]])), "pos": float((S[a][:, mask] >= 0).mean())}
        if a != "WB":
            da, du = [], []
            for b in boots:
                b = b[mask[b]]
                da.append(corr[a][b].mean() - corr["WB"][b].mean()); du.append(roc_auc_score(yc[b], msc[a][b]) - roc_auc_score(yc[b], msc["WB"][b]))
            r.update(dacc=r["acc"] - cv[[x["arm"] for x in cv if x["track"] == t].index("WB") + sum(x["track"] != t for x in cv[:0])]["acc"] if False else None)
            r.update(dacc_lo=float(np.percentile(da, 2.5)), dacc_hi=float(np.percentile(da, 97.5)), dauc_lo=float(np.percentile(du, 2.5)), dauc_hi=float(np.percentile(du, 97.5)),
                     dacc_pt=float(corr[a][mask].mean() - corr["WB"][mask].mean()), dauc_pt=float(roc_auc_score(yc[mask], msc[a][mask]) - roc_auc_score(yc[mask], msc["WB"][mask])))
        cv.append(r)
cvt = pd.DataFrame(cv).drop(columns="dacc")
print("STKN inner picks:", pd.Series(picks).value_counts().to_dict())
print("(1) grouped CV on cells\n" + cvt.round(3).to_string())

# ---------------- (2) fit on all 1040, score holdouts
full = {a: M(a).fit(Xc, yc, gid) for a in ARMS}
for a in ["STK2", "STK3", "ZAVG"]: print(a, "coef", full[a].clf.coef_.round(4), "int", full[a].clf.intercept_.round(4), "mu", full[a].mu.round(4), "sd", full[a].sd.round(4))
print("STKN pick", full["STKN"].pick, "| SHIFT g,d", round(full["SHIFT"].g, 4), round(full["SHIFT"].d, 4), "| SHIFTD g,d", round(full["SHIFTD"].g, 4), round(full["SHIFTD"].d, 4))
print("WB full coef", full["WB"].clf.coef_ / full["WB"].sd[0], "(raw-scale)")
pred = {a: (full[a].dec(Xh) >= 0).astype(int) for a in ARMS}
okh = {a: (pred[a] == yh).astype(int) for a in ARMS}
H = ["TM", "TS", "DS"]; rb = np.random.RandomState(1)
hb = []  # stratified problem-cluster bootstrap within each holdout
for _ in range(2000):
    sel = []
    for k in H:
        ii = np.where(hw.holdout.values == k)[0]; aa = hw.aid.values[ii]; ua = np.unique(aa)
        for x in rb.choice(ua, len(ua)): sel.append(ii[aa == x])
    hb.append(np.concatenate(sel))
ho = []
for a in ARMS:
    r = {"arm": a}
    for k in H:
        m = hw.holdout.values == k
        r[k] = int(okh[a][m].sum()); r[k + "_pos"] = float(pred[a][m].mean()); r[k + "_auc"] = float(roc_auc_score(yh[m], full[a].dec(Xh)[m]))
    r["total"] = r["TM"] + r["TS"] + r["DS"]
    d = okh[a] - okh["WB"]; bs = np.array([d[b].sum() for b in hb])
    r["d_total"] = int(d.sum()); r["d_lo"], r["d_hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    r["worst_set"] = int(min(r[k] - ho[0][k] for k in H)) if ho else 0
    r["gate"] = bool(r["d_total"] >= 5 and r["d_lo"] > 0 and r["worst_set"] >= -2) if a != "WB" else None
    ho.append(r)
hot = pd.DataFrame(ho)
print("(2) holdouts (correct, predicted-robust rate, AUROC) and gate vs WB\n" + hot.round(3).to_string())
json.dump({"cv": cv, "holdout": ho, "picks": pd.Series(picks).value_counts().to_dict()}, open(OUT / "stack_results.json", "w"), indent=1, default=float)

# ---------------- export the ZAVG parameters for the bundle (raw p_logit scale)
z = full["ZAVG"]
json.dump({"arm": "ZAVG", "score": "coef * ((p_wb - mu_wb)/sd_wb + (p_text - mu_text)/sd_text)/2 + intercept", "mu_wb": float(z.mu[0]), "sd_wb": float(z.sd[0]),
           "mu_text": float(z.mu[1]), "sd_text": float(z.sd[1]), "coef": float(z.clf.coef_[0, 0]), "intercept": float(z.clf.intercept_[0]), "train_n": int(len(yc)),
           "train_prior": float(yc.mean())}, open(OUT / "stack_zavg.json", "w"), indent=1)
hw.assign(zavg_score=z.dec(Xh), zavg_pred=(z.dec(Xh) >= 0).astype(int), wb_pred=(full["WB"].dec(Xh) >= 0).astype(int)).to_parquet(OUT / "holdout_zavg.parquet", index=False)
print("exported", OUT / "stack_zavg.json")
