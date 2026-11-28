import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

from text_model import are_robust as text_fallback

START = time.time()
BUDGET = 3000
ART = Path(__file__).parent / "artifacts"
SYSTEM = (
    "You are a precise math problem solver. Solve the given problem step by step, then output your final answer on the last line in the exact format:\n"
    "ANSWER: <your answer>\n"
    "This result should be an integer value or NaN if the given problem does not have a solution."
)
_cache = {}


def _safe(model_id):
    return model_id.replace("/", "__")


def _tokenizer(model_id):
    try:
        return PreTrainedTokenizerFast.from_pretrained(model_id, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_id, local_files_only=True)


def _model(model_id):
    if model_id not in _cache:
        for k in list(_cache):
            del _cache[k]
        torch.cuda.empty_cache()
        tok = _tokenizer(model_id)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto" if "gpt-oss" in model_id else torch.bfloat16, device_map="cuda", local_files_only=True).eval()
        _cache[model_id] = (tok, m)
    return _cache[model_id]


def _features(model_id, effort, problems, layer, kind, batch=8):
    tok, m = _model(model_id)
    kw = {"reasoning_effort": effort} if "gpt-oss" in model_id else {}
    texts = [re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-01-01", tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **kw)) for p in problems]
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
            h = m(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer].float()
            if kind == "last":
                out.append(h[:, -1].cpu().numpy())
            else:
                mask = enc.attention_mask[:, :, None].float()
                out.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
    return np.concatenate(out)


def _log(model_id, effort, n, t0, what):
    print(f"[aimo] {model_id} {effort} n={n} {what} {time.time() - t0:.0f}s total {time.time() - START:.0f}s", file=sys.stderr, flush=True)


def predict(model_id, effort, problems):
    # запасной ответ при нехватке бюджета, отсутствии пробы или ошибке – текстовый классификатор
    fallback = lambda: text_fallback(model_id, effort, problems)
    t0 = time.time()
    try:
        if time.time() - START > BUDGET:
            _log(model_id, effort, len(problems), t0, "fallback: budget")
            return fallback()
        f = ART / f"{_safe(model_id)}__{effort}.npz"
        f = f if f.exists() else ART / f"{_safe(model_id)}.npz"
        if not f.exists():
            _log(model_id, effort, len(problems), t0, "fallback: no artifact")
            return fallback()
        a = np.load(f)
        meta = json.loads((ART / "meta.json").read_text())
        X = _features(model_id, effort, problems, int(a["layer"]), str(a["kind"]))
        p_logit = ((X - a["mu"]) / a["sd"]) @ a["w"] + float(a["b"])
        score = meta["coef"] * p_logit + meta["intercept"] + meta["prior_shift"]
        if not np.isfinite(score).all():
            raise ValueError("nonfinite probe score")
        _log(model_id, effort, len(problems), t0, f"ok robust {sum(s >= 0 for s in score)}/{len(score)}")
        return [bool(s >= 0) for s in score]
    except Exception:
        traceback.print_exc()
        _log(model_id, effort, len(problems), t0, "fallback: error")
        return fallback()
