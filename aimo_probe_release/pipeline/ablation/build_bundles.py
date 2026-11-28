"""Build the NoWB-text Main/Small bundles from the 0.76 bundle: solution.py, text_model.py, model.json unchanged;
core.py replaced by bundle_text/core.py; artifacts/ replaced by out/text_artifacts (text ridge + text conj calibration)."""
import sys, zipfile
from pathlib import Path
W = Path(__file__).resolve().parent
SRC = Path(sys.argv[1])  # aimo_main_probe_conj.zip
SMALL_TXT = Path(sys.argv[2])  # small_076_probe.zip
src = zipfile.ZipFile(SRC)
small_txt = zipfile.ZipFile(SMALL_TXT).read("small.txt")
arts = sorted((W / "out/text_artifacts").iterdir())
for name, small in [("aimo_main_nowb_text.zip", False), ("aimo_small_nowb_text.zip", True)]:
    with zipfile.ZipFile(W / name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["solution.py", "text_model.py", "model.json"]:
            z.writestr(zipfile.ZipInfo(f, (2026, 10, 30, 12, 0, 0)), src.read(f), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("core.py", (2026, 10, 30, 12, 0, 0)), (W / "bundle_text/core.py").read_bytes(), zipfile.ZIP_DEFLATED)
        if small:
            z.writestr(zipfile.ZipInfo("small.txt", (2026, 10, 30, 12, 0, 0)), small_txt, zipfile.ZIP_DEFLATED)
        for a in arts:
            z.writestr(zipfile.ZipInfo(f"artifacts/{a.name}", (2026, 10, 30, 12, 0, 0)), a.read_bytes(), zipfile.ZIP_DEFLATED)
    print(name, (W / name).stat().st_size)
