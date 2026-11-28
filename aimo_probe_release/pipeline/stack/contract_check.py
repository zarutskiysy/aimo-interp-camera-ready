"""CPU contract check of a ZAVG-stack bundle with mocked activations. torch/transformers are stubbed; core._features
returns X = mu + sd*w*t with t chosen so the shipped WB ridge yields exactly the offline holdout p_WB; the text part
runs for real on the problem text. Decisions are compared with the offline ZAVG/WB predictions on all TM+TS+DS cases,
then three failure modes are injected (bad stack.json, missing text ridge, feature error)."""
import importlib, json, os, shutil, sys, tempfile, time, types, zipfile
from pathlib import Path
import numpy as np, pandas as pd
W = Path(__file__).resolve().parent
ZIP = Path(sys.argv[1])
for name in ["torch", "transformers", "transformers.utils", "transformers.utils.import_utils"]:
    m = types.ModuleType(name); sys.modules[name] = m
sys.modules["torch"].cuda = types.SimpleNamespace(is_available=lambda: False, init=lambda: None, empty_cache=lambda: None)
for k in ["AutoConfig", "AutoModelForCausalLM", "AutoTokenizer", "PreTrainedTokenizerFast"]:
    setattr(sys.modules["transformers"], k, object)
d = tempfile.mkdtemp(prefix="stk_"); zipfile.ZipFile(ZIP).extractall(d); sys.path.insert(0, d)
t0 = time.time(); sol = importlib.import_module("solution"); core = importlib.import_module("core")
ref = pd.read_parquet(W.parent / "ablation/out/text_reference_cases.parquet")[["holdout", "case", "model_id", "effort", "problem"]]
hz = pd.read_parquet(W / "out/holdout_zavg.parquet").merge(ref, on=["holdout", "case"])
assert len(hz) == 157
TARGET = {}
def mock_features(model_id, effort, problems, layer, kind, batch=8):
    f = core.ART / f"{core._safe(model_id)}__{effort}.npz"; f = f if f.exists() else core.ART / f"{core._safe(model_id)}.npz"
    a = np.load(f); w = a["w"]; t = (np.array([TARGET[(model_id, effort, p)] for p in problems]) - float(a["b"])) / (w @ w)
    return (a["mu"] + a["sd"] * w * t[:, None]).astype(np.float64)
core._features = mock_features
for r in hz.itertuples(): TARGET[(r.model_id, r.effort, r.problem)] = r.WB
def run(col):
    ok = n = 0
    for (m, e), g in hz.groupby(["model_id", "effort"]):
        g = g.drop_duplicates("problem"); out = sol.are_robust(m, e, g.problem.tolist())
        assert len(out) == len(g) and all(isinstance(x, bool) for x in out)
        ok += int((np.array(out, int) == g[col].values).sum()); n += len(g)
    return ok, n
res = {"stack_vs_offline_zavg": run("zavg_pred")}
st = core.ART / "stack.json"; good = st.read_text()
st.write_text("{broken"); core_stack = sys.modules.get("stack")
res["bad_stack_json_vs_wb"] = run("wb_pred"); st.write_text(good)
tq = core.ART / "text" / "Qwen__Qwen3.5-4B.npz"; shutil.move(tq, str(tq) + ".bak")
q = hz[hz.cfg == "Qwen3.5-4B"].drop_duplicates("problem")
out = sol.are_robust(q.model_id.iloc[0], q.effort.iloc[0], q.problem.tolist())
res["missing_text_qwen_vs_wb"] = (int((np.array(out, int) == q.wb_pred.values).sum()), len(q)); shutil.move(str(tq) + ".bak", tq)
def boom(*a, **k): raise RuntimeError("mock feature failure")
core._features = boom
out = sol.are_robust(q.model_id.iloc[0], q.effort.iloc[0], q.problem.tolist())
res["feature_error_text_fallback"] = (len(out), all(isinstance(x, bool) for x in out))
print(json.dumps(res), f"small.txt {'present' if Path(d, 'small.txt').exists() else 'absent'}; wall {time.time() - t0:.1f}s")
assert res["stack_vs_offline_zavg"][0] == res["stack_vs_offline_zavg"][1] and res["bad_stack_json_vs_wb"][0] == res["bad_stack_json_vs_wb"][1]
assert res["missing_text_qwen_vs_wb"][0] == res["missing_text_qwen_vs_wb"][1]
print("CONTRACT OK")
