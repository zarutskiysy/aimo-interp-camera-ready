import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perturb import nums

REPHRASE = """Rewrite the following competition math problem in different words.

Rules:
- Reword every sentence: change vocabulary, phrasing and sentence structure.
- Keep the mathematics exactly the same: every number, variable name, formula and LaTeX expression must stay as written, and no condition may be added, removed or weakened.
- The question must ask for exactly the same quantity in the same form (for example, if it asks for m+n or for a remainder modulo 1000, the rewrite must ask for the same thing).
- Do not add hints, remarks, comments or a solution.
- The final answer to the rewritten problem must be identical to the final answer of the original problem.

Output only the rewritten problem text and nothing else.
{examples}
Original problem:
{problem}"""

DOMAIN = """Rewrite the following competition math problem by moving it into a different surface story or domain (different objects, people, places or real-world context), while keeping its mathematical structure exactly the same.

Rules:
- The underlying mathematics must not change: every number, quantity and mathematical relation must be preserved exactly; keep LaTeX for any formulas you keep.
- If the problem is purely abstract, wrap the same mathematics in a short concrete story; if it already has a story, replace it with a different one.
- No condition may be added, removed or weakened, and the new story must not introduce any information that changes the answer.
- The question must ask for exactly the same quantity in the same form, so that the final answer is identical to the final answer of the original problem.
- Do not add hints, remarks, comments or a solution.

Output only the new problem text and nothing else.
{examples}
Original problem:
{problem}"""

JUDGE = """Problem A:
{a}

Problem B:
{b}

Do these two problems have exactly the same answer and require the same mathematics? Answer YES or NO."""

PROMPTS = {"rephrase": REPHRASE, "domain": DOMAIN}
FINAL = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|\w+\|>|$)", re.S)
LABEL = re.compile(r"^[\s*#]*(?:new |rewritten |modified )?problem[\s*]*:[\s*]*", re.I)


def examples(path, k=2):
    if not Path(path).exists():
        return {t: "" for t in PROMPTS}
    d = pd.read_parquet(path)
    d = d[d.dataset == "aimo-interp-challenge-sample-full"]
    out = {}
    for t in PROMPTS:
        e = d[d.type == t].assign(n=lambda x: x.original_problem.str.len()).sort_values("n").drop_duplicates("original_problem").head(k)
        out[t] = "".join(f"\nExample {i + 1}.\nOriginal: {r.original_problem}\nRewrite: {r.text}\n" for i, r in enumerate(e.itertuples()))
    return out


def chat(tok, content, effort):
    msgs = [{"role": "user", "content": content}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=effort)


def params(n, max_tokens):
    return SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=max_tokens, skip_special_tokens=False)


def final(text):
    if "<|channel|>" in text:
        m = FINAL.search(text)
        text = m.group(1) if m else ""
    text = re.sub(r"<\|\w+\|>", "", text.split("</think>")[-1]).strip()
    return LABEL.sub("", text).strip() or None


def vote(text):
    m = re.findall(r"\b(YES|NO)\b", (final(text) or "").upper())
    return bool(m) and m[-1] == "YES"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-variants", type=int, default=2)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--min-yes", type=int, default=2)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", default=str(Path(__file__).resolve().parent / "data" / "org_variants.parquet"))
    a = ap.parse_args()
    ex = examples(a.examples)

    df = pd.read_parquet(a.input)
    llm = LLM(a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, gpu_memory_utilization=0.9, seed=a.seed)
    tok = llm.get_tokenizer()

    jobs = [(i, t, p) for i, p in zip(df.id, df.problem) for t in PROMPTS]
    res = llm.generate([chat(tok, PROMPTS[t].format(problem=p, examples=ex[t]), a.effort) for _, t, p in jobs], params(a.n_variants, a.max_tokens))
    rows = [{"id": i, "type": t, "idx": k, "orig": p, "text": final(o.text), "judge_yes": 0} for (i, t, p), r in zip(jobs, res) for k, o in enumerate(r.outputs)]

    done = [r for r in rows if r["text"]]
    res = llm.generate([chat(tok, JUDGE.format(a=r["orig"], b=r["text"]), a.effort) for r in done], params(a.votes, a.max_tokens))
    for r, v in zip(done, res):
        r["judge_yes"] = sum(vote(o.text) for o in v.outputs)

    out = pd.DataFrame(rows)
    out["numbers_ok"] = [bool(t) and set(nums(p)) <= set(nums(t)) for p, t in zip(out.orig, out.text)]
    out["keep"] = out.numbers_ok & out.judge_yes.ge(a.min_yes)
    out = out.drop(columns="orig")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"no final text: {out.text.isna().sum()} / {len(out)}")
    print(out.groupby("type")[["judge_yes", "numbers_ok", "keep"]].mean().round(3))


if __name__ == "__main__":
    main()
