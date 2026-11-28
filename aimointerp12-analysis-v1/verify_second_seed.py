"""Compare observed conjunction labels before and after a second perturbation seed."""
import argparse
from pathlib import Path

import pandas as pd

FAMILIES = ["distract", "domain", "rename", "rephrase", "typos"]
KEY = ["cfg", "id"]


def compare(release, second_seed, by_config):
    pipeline = release / "pipeline"
    initial = pd.read_parquet(pipeline / "analysis/out/labels_conj.parquet").set_index(KEY)
    scores = pd.read_parquet(pipeline / "ablation/out/oof.parquet")
    calibrated = scores.set_index(KEY).index.unique()
    counts = pd.read_csv(second_seed).pivot(index=KEY, columns="family", values=["n", "errors"])
    complete = initial[initial[FAMILIES].notna().all(axis=1)].copy()
    counts = counts.reindex(complete.index)
    assert counts["n"][FAMILIES].notna().all().all() and counts["n"][FAMILIES].gt(0).all().all()
    complete["pooled"] = complete.conj.eq(1) & counts["errors"][FAMILIES].sum(axis=1).eq(0)
    tables = []
    for label, part in [("All complete cases", complete), ("Complete calibration cases", complete.loc[complete.index.isin(calibrated)])]:
        print(f"{label}: {int(part.conj.sum())}/{len(part)} before, {part.pooled.sum()}/{len(part)} after")
        table = part.groupby('cfg').agg(cells=('conj','size'), initial_positive=('conj','sum'), pooled_positive=('pooled','sum'))
        tables.append(table.astype(int).reset_index().assign(population=label))
    if by_config:
        pd.concat(tables, ignore_index=True).to_csv(by_config, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Unpacked aimo_probe_release")
    parser.add_argument("--counts", type=Path, default=Path(__file__).with_name("second_seed_counts.csv"))
    parser.add_argument("--by-config", type=Path, help="Write per-configuration counts to this CSV")
    args = parser.parse_args()
    compare(args.release, args.counts, args.by_config)
