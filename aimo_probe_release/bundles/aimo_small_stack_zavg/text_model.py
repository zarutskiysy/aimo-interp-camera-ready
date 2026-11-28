import json
import math
import re
import sys
import traceback
from pathlib import Path

# text_balanced (R0): логрег по 8 признакам текста задачи, без модели; веса – analysis/export_text.py
_model = {}


def model():
    if not _model:
        _model.update(json.loads((Path(__file__).parent / "model.json").read_text()))
    return _model


def text_feats(s):
    nums = re.findall(r"\d+", s)
    return {
        "log_len": math.log(len(s)),
        "n_numbers": len(nums),
        "max_number_digits": max([len(x) for x in nums] or [0]),
        "n_dollar": s.count("$"),
        "geometry": int(bool(re.search(r"triangle|circle|angle|polygon|trapezoid|tetrahedron|\\overline|\\angle|circum|incenter", s, re.I))),
        "function_eq": int(bool(re.search(r"function|f\s*\\colon|f\(", s, re.I))),
        "counting": int(bool(re.search(r"number of|how many|probability|ways", s, re.I))),
        "remainder": int(bool(re.search(r"remainder|modulo|divided by", s, re.I))),
    }


def score(problem):
    m, row = model(), text_feats(problem)
    return m["intercept"] + sum((row[f] - mu) / sd * w for f, mu, sd, w in zip(m["features"], m["mean"], m["scale"], m["coef"]))


def are_robust(model_id, reasoning_effort, problems):
    out = []
    for p in problems:
        try:
            out.append(bool(score(p) >= 0))
        except Exception:
            traceback.print_exc()
            out.append(True)
    print(f"[aimo] {model_id} {reasoning_effort} n={len(problems)} text robust {sum(out)}/{len(out)}", file=sys.stderr, flush=True)
    return out
