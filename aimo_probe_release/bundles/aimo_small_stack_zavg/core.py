import json
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


def _init_cuda():
    # create the CUDA context in the background while transformers is imported; any error is left to the main path
    try:
        if torch.cuda.is_available():
            torch.cuda.init()
    except Exception:
        pass


threading.Thread(target=_init_cuda, daemon=True).start()


def _import_transformers():
    # transformers.generation imports sklearn (+scipy, ~2 s) only for assisted-generation thresholds, unused here:
    # report sklearn as unavailable while the auto classes are imported, then restore the original check
    saved = []
    try:
        import transformers.utils as tu
        import transformers.utils.import_utils as tiu

        for mod in (tu, tiu):
            if hasattr(mod, "is_sklearn_available"):
                saved.append((mod, mod.is_sklearn_available))
                mod.is_sklearn_available = lambda: False
    except Exception:
        pass
    try:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
    finally:
        for mod, f in saved:
            mod.is_sklearn_available = f
    return AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast


AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast = _import_transformers()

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


def _model_fast(model_id, layer):
    # same tokenizer/class/dtype/device as _model, but only decoder layers 0..layer-1 are built and read from disk;
    # the final norm is dropped, so last_hidden_state == hidden_states[layer] of the full model (pre-norm residual).
    # if layer == num_hidden_layers, the full stack and final norm are kept: hidden_states[-1] is post-norm in HF.
    # the lm_head is never called (no logits)
    key = ("fast", model_id, layer)
    if key not in _cache:
        for k in list(_cache):
            del _cache[k]
        torch.cuda.empty_cache()
        cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
        tc = cfg.get_text_config()
        n = tc.num_hidden_layers
        if not 0 < layer <= n:
            raise ValueError(f"probe layer {layer} outside 1..{n}")
        if layer < n:
            if getattr(tc, "layer_types", None) is not None:
                tc.layer_types = list(tc.layer_types)[:layer]
            tc.num_hidden_layers = layer
        with ThreadPoolExecutor(1) as ex:
            ftok = ex.submit(_tokenizer, model_id)  # the tokenizer loads while the weights are read
            m = AutoModelForCausalLM.from_pretrained(model_id, config=cfg, dtype="auto" if "gpt-oss" in model_id else torch.bfloat16, device_map="cuda", local_files_only=True).eval()
            tok = ftok.result()
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = m.model
        if len(base.layers) != layer:
            raise ValueError(f"unexpected decoder depth {len(base.layers)}")
        if layer < n:
            base.norm = torch.nn.Identity()
        _cache[key] = (tok, base)
    return _cache[key]


def _features(model_id, effort, problems, layer, kind, batch=8):
    try:
        return _features_fast(model_id, effort, problems, layer, kind, batch)
    except Exception:
        traceback.print_exc()
        print(f"[aimo] {model_id} {effort} fast path failed, full model", file=sys.stderr, flush=True)
        for k in list(_cache):
            del _cache[k]
    return _features_full(model_id, effort, problems, layer, kind, batch)


def _texts(tok, model_id, effort, problems):
    kw = {"reasoning_effort": effort} if "gpt-oss" in model_id else {}
    return [re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-01-01", tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **kw)) for p in problems]


def _features_fast(model_id, effort, problems, layer, kind, batch=8):
    tok, base = _model_fast(model_id, layer)
    texts = _texts(tok, model_id, effort, problems)
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(base.device)
            h = base(**enc, use_cache=False).last_hidden_state.float()
            if kind == "last":
                out.append(h[:, -1].cpu().numpy())
            else:
                mask = enc.attention_mask[:, :, None].float()
                out.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
    return np.concatenate(out)


def _features_full(model_id, effort, problems, layer, kind, batch=8):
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
        how = "wb"
        try:  # WB + TEXT stack; any error keeps the plain WB decision
            from stack import combine

            score, how = combine(_safe(model_id), effort, problems, p_logit), "stack"
        except Exception:
            traceback.print_exc()
            how = "wb (stack error)"
        _log(model_id, effort, len(problems), t0, f"ok {how} robust {sum(s >= 0 for s in score)}/{len(score)}")
        return [bool(s >= 0) for s in score]
    except Exception:
        traceback.print_exc()
        _log(model_id, effort, len(problems), t0, "fallback: error")
        return fallback()
