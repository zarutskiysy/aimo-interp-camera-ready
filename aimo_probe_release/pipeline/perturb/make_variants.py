import difflib
import os
import random
import re
import zlib
from pathlib import Path

import pandas as pd

from perturb import GENS, make_variants, validate

HERE = Path(__file__).resolve().parent
GEN = HERE.parent / "gen" / "data"
TOKS = re.compile(r"\s+|\w+|[^\w\s]")


def load():
    sets = [pd.read_parquet(GEN / f"{s}.parquet").assign(set=s) for s in ("train36", "pool300", "pool_extra") if (GEN / f"{s}.parquet").exists()]
    return pd.concat([d[["id", "set", "problem"]] for d in sets], ignore_index=True)


def show(tokens):
    return "".join(tokens).replace("\n", "⏎")


def diff(a, b, ctx=5, limit=4):
    x, y = TOKS.findall(a), TOKS.findall(b)
    ops = [o[1:] for o in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes() if o[0] != "equal"]
    if len(ops) == 1:
        i = len(os.path.commonprefix([x, y]))
        n = len(os.path.commonprefix([x[i:][::-1], y[i:][::-1]]))
        ops = [(i, len(x) - n, i, len(y) - n)]
    parts = [f"…{show(x[max(i - ctx, 0):i])}[{show(x[i:j])!r}→{show(y[k:l])!r}]{show(x[j:j + ctx])}…" for i, j, k, l in ops[:limit]]
    return " | ".join(parts) + (f" (+{len(ops) - limit} more)" if len(ops) > limit else "")


def main():
    probs = load()
    rows = [
        {"id": i, "set": s, **v, "ok": validate(p, v["text"], v["type"])}
        for i, s, p in probs.itertuples(index=False)
        for v in make_variants(p, zlib.crc32(i.encode()))
    ]
    df = pd.DataFrame(rows)
    out = HERE / "data" / "variants.parquet"
    out.parent.mkdir(exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{len(probs)} problems, {len(df)} variants -> {out}")
    print(df.groupby(["type", "set"]).size().unstack().loc[list(GENS)])
    per = df.groupby(["id", "type"]).size().unstack().reindex(probs.id).fillna(0)
    print("variants per problem:", per.mean().round(2).to_dict())
    print(f"rename None: {(per['rename'] == 0).mean():.1%} of problems")
    bad = df[~df.ok]
    print(f"validation failures: {len(bad)}", bad.groupby("type").size().to_dict() if len(bad) else "")
    text = dict(zip(probs.id, probs.problem))
    for r in bad.head(5).itertuples():
        print("FAIL", r.type, r.id, diff(text[r.id], r.text))
    rng = random.Random(0)
    for t in GENS:
        print(f"\n=== {t}")
        sub = df[df.type == t]
        for r in sub.iloc[rng.sample(range(len(sub)), 3)].itertuples():
            print(f"[{r.id}] {diff(text[r.id], r.text)}")


if __name__ == "__main__":
    main()
