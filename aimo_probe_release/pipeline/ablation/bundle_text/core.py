"""NoWB-text ablation of the 0.76 recipe: the activation probe is replaced by a text ridge, no model is loaded.

p_logit = ridge(StandardScaler([TF-IDF(word 1-2 gram, 6000 terms) ++ 8 regex features of text_model.py]))
trained on the same pool problems and pass-rate logit target as the 0.76 probe (agents_ablation/ablation.py),
score = coef * p_logit + intercept with the conj calibration refitted on the out-of-fold text p_logit of the
same 1040 R1 C cells. TF-IDF reimplements sklearn TfidfVectorizer defaults (lowercase, token (?u)\\b\\w\\w+\\b,
smooth idf, l2 norm) with the stored vocabulary and idf.
"""
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from text_model import are_robust as text_fallback
from text_model import text_feats

ART = Path(__file__).parent / "artifacts"
TOKEN = re.compile(r"(?u)\b\w\w+\b")
_cache = {}


def _safe(model_id):
    return model_id.replace("/", "__")


def _load(f):
    if f not in _cache:
        a = np.load(f, allow_pickle=False)
        _cache[f] = ({t: i for i, t in enumerate(a["vocab"].tolist())}, a["idf"], a["mu"], a["sd"], a["w"], float(a["b"]))
    return _cache[f]


def _tfidf(s, vocab, idf):
    toks = TOKEN.findall(s.lower())
    v = np.zeros(len(idf))
    for g in toks + [toks[i] + " " + toks[i + 1] for i in range(len(toks) - 1)]:
        j = vocab.get(g)
        if j is not None:
            v[j] += 1.0
    v *= idf
    n = np.sqrt(v @ v)
    return v / n if n > 0 else v


def p_logit(f, problems):
    vocab, idf, mu, sd, w, b = _load(f)
    X = np.array([np.concatenate([_tfidf(p, vocab, idf), np.array(list(text_feats(p).values()), dtype=float)]) for p in problems])
    return ((X - mu) / sd) @ w + b


def predict(model_id, effort, problems):
    t0 = time.time()
    try:
        f = ART / f"{_safe(model_id)}__{effort}.npz"
        f = f if f.exists() else ART / f"{_safe(model_id)}.npz"
        if not f.exists():
            print(f"[aimo] {model_id} {effort} n={len(problems)} fallback: no artifact", file=sys.stderr, flush=True)
            return text_fallback(model_id, effort, problems)
        meta = json.loads((ART / "meta.json").read_text())
        score = meta["coef"] * p_logit(f, problems) + meta["intercept"] + meta["prior_shift"]
        if not np.isfinite(score).all():
            raise ValueError("nonfinite text score")
        print(f"[aimo] {model_id} {effort} n={len(problems)} text-ridge ok robust {int((score >= 0).sum())}/{len(score)} {time.time() - t0:.2f}s", file=sys.stderr, flush=True)
        return [bool(s >= 0) for s in score]
    except Exception:
        traceback.print_exc()
        print(f"[aimo] {model_id} {effort} n={len(problems)} fallback: error", file=sys.stderr, flush=True)
        return text_fallback(model_id, effort, problems)
