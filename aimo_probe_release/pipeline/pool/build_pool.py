import json
import re
from pathlib import Path

import pandas as pd

D = Path(__file__).parent / "data"
AUDIT = Path(__file__).parents[1] / "label_audit" / "data"
SKIP_SOURCES = {"usajmo", "usojmo"}


def to_int(s):
    s = str(s).strip().strip("$").replace("\\!", "").replace(",", "").replace("{", "").replace("}", "")
    s = re.sub(r"\\(text|mathrm)\w*", "", s).strip()
    return int(s) if re.fullmatch(r"-?\d{1,9}", s) else None


def last_boxed(sol):
    i = sol.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(sol) and depth:
        depth += {"{": 1, "}": -1}.get(sol[j], 0)
        j += 1
    return sol[i + 7 : j - 1]


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def shingles(t, k=5):
    w = norm(t).split()
    return {" ".join(w[i : i + k]) for i in range(max(1, len(w) - k + 1))}


rows = []
a = pd.read_parquet(D / "aime.parquet")
for r in a.itertuples():
    rows.append(("aime", f"aime-{r.id}", r.problem, to_int(r.answer), "aime " + re.search(r"\d{4}", r.url).group()))
for i, o in enumerate(json.loads(l) for l in open(D / "omni.jsonl")):
    if o["source"] not in SKIP_SOURCES:
        rows.append(("omni", f"omni-{i}", o["problem"], to_int(o["answer"]), f"{o['source']} d{o['difficulty']}"))
ob = pd.read_parquet(D / "olymp.parquet")
for r in ob[~ob.is_multiple_answer].itertuples():
    rows.append(("olympiadbench", f"ob-{r.id}", r.question, to_int(r.final_answer[0]), r.subfield))
for f in sorted(D.glob("math_*.parquet")):
    m = pd.read_parquet(f)
    m = m[m.level == "Level 5"]
    for i, r in enumerate(m.itertuples()):
        rows.append(("math_l5", f"{f.stem}-{i}", r.problem, to_int(last_boxed(r.solution) or ""), r.type))

p = pd.DataFrame(rows, columns=["source", "pid", "problem", "answer", "meta"]).dropna(subset=["answer"])
p["answer"] = p.answer.astype(int)
p = p[p.problem.str.len().between(40, 3000)]
p["key"] = p.problem.map(norm)
p = p.drop_duplicates("key")

refs = [pd.read_parquet(AUDIT / "train-main-v2.parquet").problem]
for n in ["val-sample", "aimo-interp-challenge-sample-full", "augmented-sample-math-agg", "augmented-sample-math-full-filtered"]:
    refs.append(pd.read_parquet(AUDIT / f"{n}.parquet").original_problem)
ref_sh = [shingles(t) for t in pd.concat(refs).drop_duplicates()]
def overlap(t):
    s = shingles(t)
    return max(len(s & r) / max(1, min(len(s), len(r))) for r in ref_sh)
p["ref_overlap"] = p.problem.map(overlap)
hits = p[p.ref_overlap >= 0.5]
p = p[p.ref_overlap < 0.5].drop(columns=["key"])

print("removed as overlapping with aimo-interp sets:", len(hits), hits.source.value_counts().to_dict())
print(p.source.value_counts().to_string())
p.to_parquet(D / "pool.parquet", index=False)
print("saved", len(p))
