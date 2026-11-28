"""Optionally plot the paired Qwen probe scores."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, help="Folder containing domain_pilot and r2_no_solution")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Use the earlier no-solution pilot sample")
    args = parser.parse_args()
    no_solution = ("domain_pilot", "no_solution_pilot", "No-solution pilot") if args.pilot else (
        "r2_no_solution", "no_solution_round2", "No-solution edits"
    )
    panels = []
    for directory, family, title in [
        ("domain_pilot", "domain", "Domain changes"),
        no_solution,
    ]:
        file = args.analysis / directory / "paired_inputs_scores.parquet"
        data = pd.read_parquet(file, columns=["family", "original_score", "variant_score"])
        panels.append((title, data.loc[data.family.eq(family)]))

    scores = np.concatenate([data[["original_score", "variant_score"]].to_numpy().ravel() for _, data in panels])
    low, high = np.floor(scores.min()), np.ceil(scores.max())
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(4.65, 2.04), layout="constrained", sharex=True, sharey=True)
    for ax, (title, data) in zip(axes, panels):
        ax.plot([low, high], [low, high], color="#555555", linewidth=0.8, linestyle="--", zorder=1)
        ax.scatter(data.original_score, data.variant_score, s=5, alpha=0.36,
                   color="#296a83", linewidths=0, zorder=2)
        ax.set(xlim=(low, high), ylim=(low, high), aspect="equal", title=title, xlabel="Original prompt score")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=0.6, length=2)
    axes[0].set_ylabel("Edited prompt score")
    fig.savefig(args.output, metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
