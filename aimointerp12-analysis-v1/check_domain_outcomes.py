"""Compare Qwen probe changes with observed domain accuracy changes, once per problem."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def summarize(rows):
    score_change = rows["score_change"].to_numpy()
    accuracy_change = rows["accuracy_change"].to_numpy()
    rng = np.random.RandomState(1)
    correlations = []
    for _ in range(2000):
        idx = rng.randint(0, len(rows), len(rows))
        correlations.append(spearmanr(score_change[idx], accuracy_change[idx]).statistic)
    return {
        "problems": len(rows), "accepted_variants": int(rows["variants"].sum()),
        "accuracy_lower": int((accuracy_change < 0).sum()),
        "accuracy_unchanged": int((accuracy_change == 0).sum()),
        "accuracy_higher": int((accuracy_change > 0).sum()),
        "spearman": float(spearmanr(score_change, accuracy_change).statistic),
        "percentile_95_ci": np.percentile(correlations, [2.5, 97.5]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Unpacked original aimo_probe_release")
    parser.add_argument("analysis", type=Path, help="Folder with completed domain_pilot run")
    args = parser.parse_args()
    scores = pd.read_parquet(args.analysis / "domain_pilot/paired_inputs_scores.parquet")
    domain = scores[scores.family == "domain"].copy()
    assert not domain.duplicated(["id", "idx"]).any()
    domain["change"] = domain.variant_score - domain.original_score
    means = domain.groupby("id").agg(score_change=("change", "mean"), variants=("change", "size"))
    labels = pd.read_parquet(args.release / "pipeline/analysis/out/labels_conj.parquet")
    eligible = labels[labels.cfg.eq("Qwen3.5-4B") & labels.domain.notna()].set_index("id")
    rows = eligible.join(means, how="left", validate="one_to_one")
    assert rows.score_change.notna().all() and rows.base_n.eq(16).all()
    rows["accuracy_change"] = rows.domain - rows.base_acc
    result = {
        "configuration": "Qwen3.5-4B", "bootstrap_seed": 1, "problem_resamples": 2000,
        "all_Qwen_candidates_with_observed_domain_accuracy": summarize(rows),
        "perfect_observed_base_accuracy": summarize(rows[rows.base_acc.eq(1)]),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
