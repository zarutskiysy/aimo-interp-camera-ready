import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import parse, prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--max-model-len", type=int, default=67584)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_parquet(a.input).iloc[a.shard :: a.nshards]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(a.model, dtype="bfloat16" if "gpt-oss" not in a.model else "auto", tensor_parallel_size=a.tp, max_model_len=a.max_model_len, gpu_memory_utilization=0.9, seed=a.seed)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=a.n, temperature=1.0, top_k=40, top_p=0.95, max_tokens=a.max_tokens, seed=a.seed)
    for c in range(0, len(df), a.chunk):
        f = out / f"s{a.shard}_c{c // a.chunk:03d}.parquet"
        if f.exists():
            continue
        part = df.iloc[c : c + a.chunk]
        t0 = time.time()
        res = llm.generate([prompt(tok, p, a.effort) for p in part.problem], sp)
        rows = [{"id": i, "k": k, "len": len(o.token_ids), "trunc": o.finish_reason == "length", "pred": parse(o.text), "nan_ans": bool(re.search(r"ANSWER:\s*\**\s*NaN", o.text, re.I)), "text": o.text} for i, r in zip(part.id, res) for k, o in enumerate(r.outputs)]
        d = pd.DataFrame(rows)
        d.to_parquet(f, index=False, compression="zstd")
        print(f.name, len(part), "problems", f"{time.time() - t0:.0f}s", f"{d.len.sum() / (time.time() - t0):.0f} tok/s", f"trunc {d.trunc.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
