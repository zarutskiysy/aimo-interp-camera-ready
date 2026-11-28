import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--effort", default=None)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

df = pd.read_parquet(a.input)
try:
    tok = PreTrainedTokenizerFast.from_pretrained(a.model)
except Exception:
    tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto" if "gpt-oss" in a.model else torch.bfloat16, device_map="auto").eval()
dev = next(model.parameters()).device

texts = [prompt(tok, p, a.effort) for p in df.problem]
last, mean, ntok = [], [], []
t0 = time.time()
with torch.inference_mode():
    for i in range(0, len(texts), a.batch):
        enc = tok(texts[i : i + a.batch], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        hs = torch.stack([h.to(dev) for h in model(**enc, output_hidden_states=True, use_cache=False).hidden_states], 1).float()
        m = enc.attention_mask[:, None, :, None].float()
        last.append(hs[:, :, -1].half().cpu())
        mean.append(((hs * m).sum(2) / m.sum(2)).half().cpu())
        ntok += enc.attention_mask.sum(1).tolist()

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_name(out.stem + ".tmp.npz")
np.savez(tmp, ids=df.id.astype(str).values.astype("U"), last=torch.cat(last).numpy(), mean=torch.cat(mean).numpy(), ntok=np.array(ntok), prompt0=texts[0])
tmp.replace(out)
print(a.model, a.effort, len(df), "prompts", f"{time.time() - t0:.1f}s", "shape", tuple(torch.cat(last).shape), "max tokens", max(ntok))
