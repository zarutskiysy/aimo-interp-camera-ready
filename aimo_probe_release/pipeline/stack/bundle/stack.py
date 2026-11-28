"""WB + TEXT stack (ZAVG) on top of the fast 0.76 probe; numpy only, no model load.

p_text = ridge(StandardScaler([TF-IDF(word 1-2 gram, 6000 terms) ++ 8 regex features of text_model.py])), the
NoWB text ridge of agents_ablation (artifacts/text/<model>[__<effort>].npz).
score  = coef * ((p_wb - mu_wb)/sd_wb + (p_text - mu_text)/sd_text)/2 + intercept   (artifacts/stack.json),
fit on the out-of-fold [p_wb, p_text] of the 1040 conj cells. core.predict calls combine(); on any exception
it keeps the plain WB decision. TF-IDF reimplements sklearn TfidfVectorizer defaults with the stored vocab/idf.
"""
import json
import re
from pathlib import Path

import numpy as np

from text_model import text_feats

ART = Path(__file__).parent / "artifacts"
TOKEN = re.compile(r"(?u)\b\w\w+\b")
_cache = {}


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


def p_text(f, problems):
    vocab, idf, mu, sd, w, b = _load(f)
    X = np.array([np.concatenate([_tfidf(p, vocab, idf), np.array(list(text_feats(p).values()), dtype=float)]) for p in problems])
    return ((X - mu) / sd) @ w + b


def combine(safe_name, effort, problems, p_wb):
    p_wb = np.asarray(p_wb, dtype=float)
    f = ART / "text" / f"{safe_name}__{effort}.npz"
    f = f if f.exists() else ART / "text" / f"{safe_name}.npz"
    if not f.exists():
        raise FileNotFoundError(f"no text artifact {f.name}")
    st = json.loads((ART / "stack.json").read_text())
    pt = p_text(f, problems)
    if pt.shape != p_wb.shape:
        raise ValueError(f"shape {pt.shape} vs {p_wb.shape}")
    score = st["coef"] * ((p_wb - st["mu_wb"]) / st["sd_wb"] + (pt - st["mu_text"]) / st["sd_text"]) / 2 + st["intercept"]
    if not np.isfinite(score).all():
        raise ValueError("nonfinite stack score")
    return score
