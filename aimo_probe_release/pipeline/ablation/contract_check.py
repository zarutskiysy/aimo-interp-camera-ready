"""CPU contract check of a NoWB-text bundle: unzip to a temp dir, import solution.are_robust in a fresh process,
call it per config on organizer holdout cases (TM/TS/DS), compare decisions and p_logit with ablation.py's offline
sklearn computation (out/text_reference_cases.parquet). Asserts no torch/transformers import."""
import importlib, os, sys, tempfile, time, zipfile
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np, pandas as pd
W = Path(__file__).resolve().parent
ZIP, PER_CFG = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0
ref = pd.read_parquet(W / "out/text_reference_cases.parquet")
d = tempfile.mkdtemp(prefix="nowb_")
zipfile.ZipFile(ZIP).extractall(d)
sys.path.insert(0, d)
t0 = time.time()
sol = importlib.import_module("solution")
core = importlib.import_module("core")
ok, n, maxd = 0, 0, 0.0
for cfg, g in ref.groupby("cfg"):
    g = g.drop_duplicates("problem")
    if PER_CFG:
        g = g.head(PER_CFG)
    m, e = g.model_id.iloc[0], g.effort.iloc[0]
    out = sol.are_robust(m, e, g.problem.tolist())
    f = core.ART / f"{core._safe(m)}__{e}.npz"
    f = f if f.exists() else core.ART / f"{core._safe(m)}.npz"
    pl = core.p_logit(f, g.problem.tolist())
    maxd = max(maxd, float(np.abs(pl - g.p_logit.values).max()))
    agree = int((np.array(out, int) == g.pred.values).sum())
    ok += agree; n += len(g)
    print(f"{cfg:26s} {m} effort={e} n={len(g)} robust {sum(out)} agree-offline {agree}/{len(g)}", flush=True)
print(f"TOTAL agree {ok}/{n}; max|p_logit runtime - sklearn| {maxd:.2e}; small.txt {'present' if Path(d, 'small.txt').exists() else 'absent'}; "
      f"torch imported: {'torch' in sys.modules}; transformers imported: {'transformers' in sys.modules}; wall {time.time() - t0:.1f}s")
assert ok == n and maxd < 1e-6 and 'torch' not in sys.modules
