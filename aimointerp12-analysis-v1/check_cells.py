"""Reproduce cached-score subset comparisons and the paired holdout test from the submitted archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("release", type=Path, help="Unpacked aimo_probe_release directory")
root = parser.parse_args().release / "pipeline"
oof = pd.read_parquet(root / "ablation/out/oof.parquet")
labels = pd.read_parquet(root / "analysis/out/labels_conj.parquet")
scores = oof.pivot(index=["cfg", "id", "y"], columns="arm", values="p_logit").reset_index()
cells = scores.merge(labels, on=["cfg", "id"], validate="one_to_one")
assert len(cells) == 1040 and cells.y.eq(cells.conj).all()
families = ["distract", "domain", "rename", "rephrase", "typos"]
all_cases = np.ones(len(cells), dtype=bool)
solvable = cells.base_acc.eq(1).to_numpy()
complete = cells[families].notna().all(axis=1).to_numpy()
print("Calibration: base_n counts", cells.base_n.value_counts().to_dict(), "perturbed n (min, median, max)", cells.pert_n.agg(["min", "median", "max"]).tolist())
print("Missing families:", cells[families].isna().sum().to_dict())
print("One missing or more:", (~complete).sum(), "positive rates:", cells.y[complete].mean(), cells.y[~complete].mean())

def fit_predict(training, test, cols, data):
    train_scores, test_scores = data[training][:, cols], data[test][:, cols]
    mean, scale = train_scores.mean(axis=0), train_scores.std(axis=0)
    train_scores = ((train_scores - mean) / scale).mean(axis=1, keepdims=True)
    test_scores = ((test_scores - mean) / scale).mean(axis=1, keepdims=True)
    model = LogisticRegression(C=1.0).fit(train_scores, y[training])
    return model.decision_function(test_scores)

y = cells.y.to_numpy()
ids = cells.id.to_numpy()
unique = np.unique(ids)
data = cells[["WB", "TEXT"]].to_numpy()
populations = {"all": all_cases, "base1": solvable, "base<1": ~solvable, "complete": complete,
               "base1_and_complete": solvable & complete}
arms = {"stack": [0, 1], "text": [1], "wb": [0]}

def evaluate(train_population, eval_populations):
    numbers = {(name, arm): [] for name in eval_populations for arm in arms}
    for seed in range(10):
        permutation = dict(zip(unique, np.random.RandomState(seed).permutation(len(unique))))
        folds = np.array([permutation[problem] % 5 for problem in ids])
        for arm, cols in arms.items():
            out = np.empty(len(cells))
            for k in range(5):
                train, test = (folds != k) & train_population, folds == k
                out[test] = fit_predict(train, test, cols, data)
            for name, keep in eval_populations.items():
                truth = y[keep]
                acc = ((out[keep] >= 0) == truth).mean()
                auc = roc_auc_score(truth, out[keep]) if len(np.unique(truth)) == 2 else None
                numbers[name, arm].append((acc, auc))
    return {name: {"n": int(keep.sum()), "positive": float(y[keep].mean()),
                    **{arm: [float(np.mean([m[0] for m in numbers[name, arm]])),
                             float(np.mean([m[1] for m in numbers[name, arm]])) if numbers[name, arm][0][1] is not None else None]
                       for arm in arms}} for name, keep in eval_populations.items()}

print("Original calibration, subset evaluation", json.dumps(evaluate(all_cases, populations), indent=1))
for name in ("base1", "complete", "base1_and_complete"):
    print("Restricted calibration", name, json.dumps(evaluate(populations[name], {name: populations[name]})))

holdouts = pd.read_parquet(root / "ablation/out/holdout_scores.parquet")
h = holdouts.pivot(index=["holdout", "aid", "cfg", "y", "case"], columns="arm", values="p_logit").reset_index()
identity = lambda chunk: set(chunk[["aid", "cfg", "y"]].itertuples(index=False, name=None))
assert identity(h[h.holdout == "TS"]).issubset(identity(h[h.holdout == "TM"]))
unique_holdout = h[h.holdout.isin(["TM", "DS"])]
X = unique_holdout[["WB", "TEXT"]].to_numpy()
mu, scale = data.mean(axis=0), data.std(axis=0)
correct = {}
for arm, cols in arms.items():
    lr = LogisticRegression(C=1.0).fit(((data[:, cols] - mu[cols]) / scale[cols]).mean(1, keepdims=True), y)
    pred = lr.predict(((X[:, cols] - mu[cols]) / scale[cols]).mean(1, keepdims=True))
    correct[arm] = pred == unique_holdout.y.to_numpy()
a, b = correct["stack"], correct["text"]
n10, n01 = int((a & ~b).sum()), int((b & ~a).sum())
print("Deduplicated holdout:", {key: int(flags.sum()) for key, flags in correct.items()},
      "discordance", n10, n01, "McNemar p", binomtest(n10, n10 + n01, 0.5).pvalue)
