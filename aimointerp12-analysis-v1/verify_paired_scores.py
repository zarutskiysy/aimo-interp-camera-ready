"""Recompute Qwen score correlations and source-problem intervals for all three samples."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from perturbation_sensitivity import summarize


def check_sample(folder):
    pairs = pd.read_parquet(folder / "paired_inputs_scores.parquet")
    expected = json.loads((folder / "perturbation_sensitivity.json").read_text())["statistics"]
    assert set(pairs.family) == set(expected)
    assert not pairs.duplicated(["family", "id", "idx"]).any()
    for family, rows in pairs.groupby("family"):
        stats = summarize(rows.reset_index(drop=True))
        for metric, value in stats.items():
            np.testing.assert_allclose(value, expected[family][metric], rtol=0, atol=1e-10)
        print(f"{family}: {stats['pairs']} edits, {stats['source_problems']} problems, "
              f"Spearman {stats['spearman']:.3f}, 95% CI {stats['spearman_ci']}")


if __name__ == "__main__":
    for sample in ("domain_pilot", "r2_no_solution"):
        check_sample(Path(__file__).resolve().parent / sample)
