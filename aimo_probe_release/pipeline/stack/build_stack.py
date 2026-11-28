"""Build Main/Small ZAVG-stack bundles from the fast 0.76 bundle (bundles/main_076_fast.zip):
solution.py, text_model.py, model.json, artifacts/*.npz|meta.json unchanged; core.py patched so that predict() passes
the WB p_logit to stack.combine() and keeps the WB score on any stack error; adds stack.py, artifacts/text/* (NoWB text
ridges, ablation/out/text_artifacts minus its meta.json) and artifacts/stack.json. Small adds small.txt."""
import hashlib, sys, zipfile
from pathlib import Path
W = Path(__file__).resolve().parent
B = W.parents[1] / "bundles"
SRC = B / "main_076_fast.zip"
SMALL = B / "small_076_probe.zip"
TA = W.parent / "ablation/out/text_artifacts"
assert hashlib.sha256(SRC.read_bytes()).hexdigest() == "35932a33f2c44a6f54a140e2cac5a70f337186481306dcfd9741cc5483c59b2f"
src = zipfile.ZipFile(SRC)
core = src.read("core.py").decode()
old = """        score = meta["coef"] * p_logit + meta["intercept"] + meta["prior_shift"]
        if not np.isfinite(score).all():
            raise ValueError("nonfinite probe score")
        _log(model_id, effort, len(problems), t0, f"ok robust {sum(s >= 0 for s in score)}/{len(score)}")"""
new = """        score = meta["coef"] * p_logit + meta["intercept"] + meta["prior_shift"]
        if not np.isfinite(score).all():
            raise ValueError("nonfinite probe score")
        how = "wb"
        try:  # WB + TEXT stack; any error keeps the plain WB decision
            from stack import combine

            score, how = combine(_safe(model_id), effort, problems, p_logit), "stack"
        except Exception:
            traceback.print_exc()
            how = "wb (stack error)"
        _log(model_id, effort, len(problems), t0, f"ok {how} robust {sum(s >= 0 for s in score)}/{len(score)}")"""
assert core.count(old) == 1
core = core.replace(old, new)
T = (2026, 10, 31, 12, 0, 0)
for name, small in [("aimo_main_stack_zavg.zip", False), ("aimo_small_stack_zavg.zip", True)]:
    with zipfile.ZipFile(W / name, "w", zipfile.ZIP_DEFLATED) as z:
        for i in src.infolist():
            if i.is_dir():
                continue
            z.writestr(zipfile.ZipInfo(i.filename, T), core if i.filename == "core.py" else src.read(i.filename), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("stack.py", T), (W / "bundle/stack.py").read_bytes(), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("artifacts/stack.json", T), (W / "out/stack_zavg.json").read_bytes(), zipfile.ZIP_DEFLATED)
        for a in sorted(TA.glob("*.npz")):
            z.writestr(zipfile.ZipInfo(f"artifacts/text/{a.name}", T), a.read_bytes(), zipfile.ZIP_DEFLATED)
        if small:
            z.writestr(zipfile.ZipInfo("small.txt", T), zipfile.ZipFile(SMALL).read("small.txt"), zipfile.ZIP_DEFLATED)
    print(name, (W / name).stat().st_size, hashlib.sha256((W / name).read_bytes()).hexdigest())
