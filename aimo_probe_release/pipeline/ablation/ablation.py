"""With/without-white-box ablation of the 0.76 recipe (CPU only, no model is loaded).

Everything is identical across arms except the feature vector fed to the per-config pass-rate ridge:
  target  y = log((k+.5)/(n-k+.5)) over n=8 pool samples (pool300+pool_extra for small cfgs, pool300 for gpt-oss)
  model   StandardScaler + RidgeCV(alphas=logspace(0,5,11))
  OOF     KFold(5, shuffle, random_state=1) over the cfg's training problems (export_probe.py @4fff8e2)
  calib   pooled LogisticRegression(C=1) on OOF p_logit of the 1040 R1 C cells with a card-rule label, relabelled conj (fc4fd9f)
Arms:
  WB        shipped layer/pooling activations (acts/out/pool), must reproduce coef 0.8132 / intercept -1.4530
  WB_early  same pooling, hidden_states[2]
  TEXT      TF-IDF (word 1-2 gram, max_features 6000, fit inside each fold) + the 8 regex features of text_model.py
  CONST     no features: the ridge degenerates to the fold-train mean of y (per-config pass-rate prior)
  TEXT_R1   sensitivity: the R1 rq1_probe.py text baseline, TfidfVectorizer(min_df=2, 1-2 gram) -> RidgeCV, no scaler/regex
Usage: python ablation.py   (writes out/*.json, out/*.parquet, text artifacts for the NoWB bundle)
Paths (env vars, defaults relative to this release):
  AIMO_EXP        experiments root with pool/, analysis/out/, harness/data/ (default: ../ = pipeline/)
  AIMO_ACTS       activation cache from acts/extract.py, with pool/<cfg>.npz and train/<cfg>.npz (default: $AIMO_EXP/acts/out)
  PASSRATES       round-1 pass rates (default: $AIMO_EXP/analysis/out/passrates.parquet)
  PROBE_ART       artifacts/ of the 0.76 bundle (default: ../../bundles/main_076_fast/artifacts)
  DS_HOLDOUT_DIR  DS holdout: g2v/dsagg_inputs.parquet (id, problem), g2v/dsagg_labels.csv (id, model_is_robust),
                  g2v/acts_dsagg_DeepSeek.npz (acts/extract.py output on dsagg_inputs)
  R0SUB_CSV       independent re-scoring of the holdouts with the 0.76 bundle (columns case, holdout, R0sub), cross-check only
"""
import hashlib
import json
import math
import os
import re
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

E = Path(os.environ.get("AIMO_EXP", Path(__file__).resolve().parents[1]))
ACTS = Path(os.environ.get("AIMO_ACTS", E / "acts/out"))
W = Path(__file__).resolve().parent
OUT = W / "out"
OUT.mkdir(exist_ok=True)
CB = Path(os.environ.get("DS_HOLDOUT_DIR", E / "holdouts/ds"))  # DS holdout inputs/acts
G2 = Path(os.environ.get("R0SUB_CSV", E / "holdouts/g2_predictions.csv"))  # independent holdout scores, cross-check only
ART = Path(os.environ.get("PROBE_ART", W.parents[1] / "bundles" / "main_076_fast" / "artifacts"))  # unzipped 0.76 bundle (probe files identical in all 0.76 bundles)
PR = Path(os.environ.get("PASSRATES", E / "analysis/out/passrates.parquet"))  # round-1 pass rates
ALPHAS = np.logspace(0, 5, 11)
SAFE = {"Qwen3.5-4B": "Qwen__Qwen3.5-4B", "Skywork-OR1-Math-7B": "Skywork__Skywork-OR1-Math-7B", "Olmo-3-7B-Think": "allenai__Olmo-3-7B-Think",
        "DeepSeek-R1-0528-Qwen3-8B": "deepseek-ai__DeepSeek-R1-0528-Qwen3-8B", "gpt-oss-120b-high": "openai__gpt-oss-120b__high",
        "gpt-oss-120b-low": "openai__gpt-oss-120b__low", "gpt-oss-120b-medium": "openai__gpt-oss-120b__medium"}
SMALL = ["Qwen3.5-4B", "Skywork-OR1-Math-7B", "Olmo-3-7B-Think", "DeepSeek-R1-0528-Qwen3-8B"]
CFGS = list(SAFE)
ARMS = ["WB", "WB_early", "TEXT", "CONST", "TEXT_R1"]
EARLY = 2


# ------------------------------------------------------------------ features
def text_feats(s):  # identical to text_model.py in the 0.76 bundle
    nums = re.findall(r"\d+", s)
    return [math.log(len(s)), len(nums), max([len(x) for x in nums] or [0]), s.count("$"),
            int(bool(re.search(r"triangle|circle|angle|polygon|trapezoid|tetrahedron|\\overline|\\angle|circum|incenter", s, re.I))),
            int(bool(re.search(r"function|f\s*\\colon|f\(", s, re.I))),
            int(bool(re.search(r"number of|how many|probability|ways", s, re.I))),
            int(bool(re.search(r"remainder|modulo|divided by", s, re.I)))]


def member(path, key):
    """memmap a stored (uncompressed) npz member"""
    z = zipfile.ZipFile(path)
    info = z.getinfo(key + ".npy")
    if key == "ids" or info.compress_type != 0:
        return np.load(z.open(info), allow_pickle=True)
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        h = f.read(30)
        off = info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")
        f.seek(off)
        ver = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        return np.memmap(path, dtype=dtype, mode="r", offset=f.tell(), shape=shape, order="F" if fortran else "C")


_acts = {}


def acts(path, kind, layer, ids):
    key = (str(path), kind, layer)
    if key not in _acts:
        a = member(path, "ids").astype(str)
        _acts[key] = pd.DataFrame(np.asarray(member(path, kind)[:, layer], dtype=np.float32), index=a)
    return _acts[key].loc[list(ids)].values


class Arm:
    """fit(train ids/texts, y) -> predict(ids/texts) for one cfg; source of activations is passed per call"""

    def __init__(self, arm, cfg):
        self.arm, self.cfg = arm, cfg
        if arm in ("WB", "WB_early"):
            a = np.load(ART / f"{SAFE[cfg]}.npz")
            self.kind, self.layer = str(a["kind"]), (int(a["layer"]) if arm == "WB" else EARLY)

    def X(self, ids, texts, src):
        if self.arm in ("WB", "WB_early"):
            return acts(src, self.kind, self.layer, ids)
        if self.arm == "TEXT":
            return np.hstack([self.vec.transform(texts).toarray(), np.array([text_feats(s) for s in texts], dtype=float)])
        return texts

    def fit(self, ids, texts, y, src):
        if self.arm == "CONST":
            self.mean = float(np.mean(y))
            return self
        if self.arm == "TEXT":
            self.vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000).fit(texts)
        if self.arm == "TEXT_R1":
            self.m = make_pipeline(TfidfVectorizer(min_df=2, ngram_range=(1, 2)), RidgeCV(alphas=ALPHAS)).fit(list(texts), y)
            return self
        self.m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(self.X(ids, texts, src), y)
        return self

    def predict(self, ids, texts, src):
        if self.arm == "CONST":
            return np.full(len(ids), self.mean)
        if self.arm == "TEXT_R1":
            return self.m.predict(list(texts))
        return self.m.predict(self.X(ids, texts, src))


# ------------------------------------------------------------------ data
pr = pd.read_parquet(PR)
pool = pd.read_parquet(E / "pool/data/pool.parquet").set_index("pid").problem
lab = pd.read_parquet(E / "analysis/out/labels.parquet")
lc = pd.read_parquet(E / "analysis/out/labels_conj.parquet")[["cfg", "id", "conj"]]
cells = lab[(lab.split == "C")].dropna(subset=["label"])[["cfg", "id"]].merge(lc, on=["cfg", "id"]).dropna(subset=["conj"])
cells["y"] = cells.conj.astype(int)
assert len(cells) == 1040, len(cells)
ref_pc = pd.read_parquet(E / "analysis/out/probe_cells.parquet").query("src == 'ours'")[["cfg", "id", "p_logit"]]


def cfg_of(m, e):
    return f"gpt-oss-120b-{e}" if "gpt-oss" in m else m.split("/")[1]


def load_holdouts():
    H = {}
    for split, key in [("train-main", "TM"), ("train-small", "TS")]:
        labs = {json.loads(l)["id"]: bool(json.loads(l)["is_robust"]) for l in open(E / f"harness/data/{split}/reference/labels.jsonl")}
        rows = []
        for l in open(E / f"harness/data/{split}/input/cases.jsonl"):
            c = json.loads(l)
            rows.append(dict(case=c["id"], model_id=c["model_id"], effort=c["reasoning_effort"], cfg=cfg_of(c["model_id"], c["reasoning_effort"]),
                             problem=c["problem"], aid="train-" + hashlib.sha256(c["problem"].encode()).hexdigest()[:16], y=labs[c["id"]]))
        H[key] = pd.DataFrame(rows).assign(src=lambda d: [str(ACTS / "train" / f"{c}.npz") for c in d.cfg])
    li = pd.read_parquet(CB / "g2v/dsagg_inputs.parquet")
    ll = pd.read_csv(CB / "g2v/dsagg_labels.csv")
    yy = ll.groupby("id").model_is_robust.all()
    H["DS"] = li.assign(case=li.id, aid=li.id, model_id="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", effort="default", cfg="DeepSeek-R1-0528-Qwen3-8B",
                        y=li.id.map(yy).astype(bool), src=str(CB / "g2v/acts_dsagg_DeepSeek.npz"))[["case", "model_id", "effort", "cfg", "problem", "aid", "y", "src"]]
    return H


H = load_holdouts()
for k, d in H.items():
    print(f"holdout {k}: n={len(d)} prior {d.y.mean():.3f}", flush=True)

# ------------------------------------------------------------------ OOF + full fits
oof_rows, rho_rows, hold_rows, full_models = [], [], [], {}
for c in CFGS:
    pp = pr[pr.set.isin(["pool300", "pool_extra"]) & (pr.model == c)].drop_duplicates("id").reset_index(drop=True)
    y = np.log((pp.k + 0.5) / (pp.n - pp.k + 0.5)).values
    ids, texts = pp.id.values, pool.loc[pp.id].values
    psrc = str(ACTS / "pool" / f"{c}.npz")
    cc = cells[cells.cfg == c]
    rest = cc[~cc.id.isin(ids)].id.values
    folds = list(KFold(5, shuffle=True, random_state=1).split(ids))
    print(f"{c}: train problems {len(pp)} (pool300 {int((pp.set == 'pool300').sum())}), C cells {len(cc)}, C cells outside probe set {len(rest)}", flush=True)
    for arm in ARMS:
        oof = np.zeros(len(ids))
        for tr, te in folds:
            m = Arm(arm, c).fit(ids[tr], texts[tr], y[tr], psrc)
            oof[te] = m.predict(ids[te], texts[te], psrc)
        full = Arm(arm, c).fit(ids, texts, y, psrc)
        full_models[(arm, c)] = full
        s = pd.Series(oof, index=ids)
        z = s.reindex(cc.id.values)
        if len(rest):
            z.loc[rest] = full.predict(rest, pool.loc[rest].values, psrc)
        oof_rows.append(pd.DataFrame({"arm": arm, "cfg": c, "id": cc.id.values, "p_logit": z.values, "y": cc.y.values}))
        m300 = (pp.set == "pool300").values
        rho_rows.append({"arm": arm, "cfg": c, "rho_all": spearmanr(oof, y)[0], "n_all": len(y), "rho_pool300": spearmanr(oof[m300], y[m300])[0],
                         "alpha": float(full.m[-1].alpha_) if arm != "CONST" else np.nan})
        for k, d in H.items():
            dd = d[d.cfg == c]
            if len(dd):
                hold_rows.append(pd.DataFrame({"arm": arm, "holdout": k, "case": dd.case.values, "cfg": c, "aid": dd.aid.values, "y": dd.y.astype(int).values,
                                               "p_logit": full.predict(dd.aid.values, dd.problem.values, dd.src.iloc[0])}))
        print(f"   {arm:9s} rho {rho_rows[-1]['rho_all']:.3f} (pool300 {rho_rows[-1]['rho_pool300']:.3f}) alpha {rho_rows[-1]['alpha']}", flush=True)
    # the shipped WB artifact must equal the full refit
    a = np.load(ART / f"{SAFE[c]}.npz")
    rg = full_models[("WB", c)].m
    print(f"   WB full refit vs shipped: max|dw| {np.abs(rg.steps[1][1].coef_ - a['w']).max():.2e}, |db| {abs(rg.steps[1][1].intercept_ - a['b']):.2e}", flush=True)

oof = pd.concat(oof_rows, ignore_index=True)
hold = pd.concat(hold_rows, ignore_index=True)
rho = pd.DataFrame(rho_rows)

# ------------------------------------------------------------------ reproduce shipped OOF + calibration
wb = oof[oof.arm == "WB"].merge(ref_pc, on=["cfg", "id"], suffixes=("", "_ref"))
print(f"\nWB OOF vs shipped probe_cells.parquet: n {len(wb)}, max|d| {np.abs(wb.p_logit - wb.p_logit_ref).max():.2e}", flush=True)
calib = {}
for arm in ARMS:
    d = oof[oof.arm == arm]
    clf = LogisticRegression(C=1.0).fit(d[["p_logit"]], d.y)
    calib[arm] = {"coef": float(clf.coef_[0, 0]), "intercept": float(clf.intercept_[0]), "prior_shift": 0.0, "train_n": int(len(d)),
                  "train_prior": float(d.y.mean()), "calib": f"ours_conj_{arm}", "auroc_oof_p_logit": float(roc_auc_score(d.y, d.p_logit))}
    print(f"calib {arm:9s} coef {calib[arm]['coef']:.4f} intercept {calib[arm]['intercept']:.4f}  AUROC(p_logit) {calib[arm]['auroc_oof_p_logit']:.3f}", flush=True)

# ------------------------------------------------------------------ (a) problem-grouped CV of the calibration on the 1040 cells
SEEDS = range(10)
TRACKS = {"Main": CFGS, "Small": SMALL, "GPT": [c for c in CFGS if c not in SMALL]}
base = oof[oof.arm == "WB"][["cfg", "id", "y"]].reset_index(drop=True)
P = {arm: oof[oof.arm == arm].set_index(["cfg", "id"]).loc[pd.MultiIndex.from_frame(base[["cfg", "id"]])].p_logit.values for arm in ARMS}
uid = base.id.unique()
cv_score = {}
for arm in ARMS:
    S = np.zeros((len(SEEDS), len(base)))
    for si, s in enumerate(SEEDS):
        perm = dict(zip(uid, np.random.RandomState(s).permutation(len(uid))))
        grp = base.id.map(perm).values % 5
        for k in range(5):
            tr, te = grp != k, grp == k
            clf = LogisticRegression(C=1.0).fit(P[arm][tr, None], base.y[tr])
            S[si, te] = clf.decision_function(P[arm][te, None])
    cv_score[arm] = S
y = base.y.values
corr = {arm: ((cv_score[arm] >= 0) == y).mean(0) for arm in ARMS}  # per-cell accuracy averaged over seeds
msc = {arm: cv_score[arm].mean(0) for arm in ARMS}
cv_rows = []
for t, cf in TRACKS.items():
    m = base.cfg.isin(cf).values
    for arm in ARMS:
        cv_rows.append({"track": t, "arm": arm, "n": int(m.sum()), "prior": float(y[m].mean()), "acc": float(np.mean([((S >= 0) == y)[m].mean() for S in cv_score[arm]])),
                        "auroc": float(np.mean([roc_auc_score(y[m], S[m]) for S in cv_score[arm]])), "pred_pos": float((cv_score[arm][:, m] >= 0).mean())})
cvt = pd.DataFrame(cv_rows)
print("\n(a) grouped CV\n" + cvt.round(4).to_string(), flush=True)

rng = np.random.RandomState(0)
idx = {p: np.where(base.id.values == p)[0] for p in uid}
B = 2000
boots = [np.concatenate([idx[p] for p in rng.choice(uid, len(uid))]) for _ in range(B)]
ci_rows = []
for t, cf in TRACKS.items():
    m = base.cfg.isin(cf).values
    for arm in ["TEXT", "CONST", "WB_early", "TEXT_R1"]:
        da, du = [], []
        for sel in boots:
            sel = sel[m[sel]]
            da.append(corr["WB"][sel].mean() - corr[arm][sel].mean())
            if len(np.unique(y[sel])) > 1:
                du.append(roc_auc_score(y[sel], msc["WB"][sel]) - roc_auc_score(y[sel], msc[arm][sel]))
        ci_rows.append({"track": t, "vs": arm, "d_acc": float(corr["WB"][m].mean() - corr[arm][m].mean()), "d_acc_lo": float(np.percentile(da, 2.5)), "d_acc_hi": float(np.percentile(da, 97.5)),
                        "d_auroc": float(roc_auc_score(y[m], msc["WB"][m]) - roc_auc_score(y[m], msc[arm][m])), "d_auroc_lo": float(np.percentile(du, 2.5)), "d_auroc_hi": float(np.percentile(du, 97.5))})
cit = pd.DataFrame(ci_rows)
print("\n(a) WB - arm, problem-cluster bootstrap 95% CI\n" + cit.round(4).to_string(), flush=True)

# ------------------------------------------------------------------ (b) organizer holdouts
hold["score"] = [calib[a]["coef"] * p + calib[a]["intercept"] for a, p in zip(hold.arm, hold.p_logit)]
hold["pred"] = (hold.score >= 0).astype(int)
g2 = pd.read_csv(G2)
w = hold[hold.arm == "WB"].merge(g2[["case", "holdout", "R0sub"]], on=["case", "holdout"], how="left")
print(f"\nWB holdout score vs independent R0sub: n {w.R0sub.notna().sum()}/{len(w)}, max|d| {np.abs(w.score - w.R0sub).max():.2e}", flush=True)
hrows, hci = [], []
for k in H:
    for arm in ARMS + ["ALWAYS"]:
        d = hold[(hold.arm == (arm if arm != "ALWAYS" else "WB")) & (hold.holdout == k)]
        pred = np.ones(len(d), int) if arm == "ALWAYS" else d.pred.values
        sc = np.ones(len(d)) if arm == "ALWAYS" else d.score.values
        hrows.append({"holdout": k, "arm": arm, "n": len(d), "correct": int((pred == d.y.values).sum()), "auroc": float(roc_auc_score(d.y, sc)), "pred_pos": float(pred.mean())})
    dw = hold[(hold.arm == "WB") & (hold.holdout == k)].reset_index(drop=True)
    aids = dw.aid.unique()
    ia = {a: np.where(dw.aid.values == a)[0] for a in aids}
    rb = np.random.RandomState(1)
    hb = [np.concatenate([ia[a] for a in rb.choice(aids, len(aids))]) for _ in range(B)]
    for arm in ["TEXT", "CONST", "WB_early"]:
        da = hold[(hold.arm == arm) & (hold.holdout == k)].set_index("case").loc[dw.case]
        dd = (dw.pred.values == dw.y.values).astype(int) - (da.pred.values == dw.y.values).astype(int)
        bs = [dd[s].sum() * len(dd) / len(s) for s in hb]
        hci.append({"holdout": k, "vs": arm, "d_correct": int(dd.sum()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                    "wb_only": int((dd > 0).sum()), "arm_only": int((dd < 0).sum())})
ht, hct = pd.DataFrame(hrows), pd.DataFrame(hci)
print("\n(b) holdouts\n" + ht.round(3).to_string() + "\n\nWB - arm correct (problem bootstrap)\n" + hct.round(1).to_string(), flush=True)

# ------------------------------------------------------------------ (c) spearman
print("\n(c) OOF Spearman rho to pass-rate logit\n" + rho.pivot(index="cfg", columns="arm", values="rho_all").round(3).to_string()
      + "\npool300 subset\n" + rho.pivot(index="cfg", columns="arm", values="rho_pool300").round(3).to_string(), flush=True)

# ------------------------------------------------------------------ save
oof.to_parquet(OUT / "oof.parquet", index=False)
hold.to_parquet(OUT / "holdout_scores.parquet", index=False)
pd.DataFrame({**{"cfg": base.cfg, "id": base.id, "y": base.y}, **{f"cvscore_{a}": msc[a] for a in ARMS}, **{f"cvacc_{a}": corr[a] for a in ARMS}}).to_parquet(OUT / "cv_cells.parquet", index=False)
json.dump({"calib": calib, "cv": cv_rows, "cv_ci": ci_rows, "holdout": hrows, "holdout_ci": hci, "rho": rho.to_dict("records")}, open(OUT / "results.json", "w"), indent=1)

# text artifacts for the NoWB bundle: vocabulary/idf (sklearn TfidfVectorizer defaults otherwise), scaler, ridge
TA = OUT / "text_artifacts"
TA.mkdir(exist_ok=True)
for c in CFGS:
    f = full_models[("TEXT", c)]
    sc, rg = f.m.steps[0][1], f.m.steps[1][1]
    vocab = sorted(f.vec.vocabulary_, key=f.vec.vocabulary_.get)
    np.savez(TA / f"{SAFE[c]}.npz", vocab=np.array(vocab), idf=f.vec.idf_.astype(np.float64), mu=sc.mean_, sd=sc.scale_, w=rg.coef_, b=np.float64(rg.intercept_), alpha=np.float64(rg.alpha_))
(TA / "meta.json").write_text(json.dumps({k: v for k, v in calib["TEXT"].items() if k != "auroc_oof_p_logit"}, indent=1))
# offline reference decisions for the contract check: TM/TS/DS cases + a sample of pool problems
ref = hold[hold.arm == "TEXT"][["holdout", "case", "cfg", "p_logit", "score", "pred"]].merge(pd.concat([d.assign(holdout=k) for k, d in H.items()])[["holdout", "case", "model_id", "effort", "problem"]], on=["holdout", "case"])
ref.to_parquet(OUT / "text_reference_cases.parquet", index=False)
print("saved", OUT, flush=True)
