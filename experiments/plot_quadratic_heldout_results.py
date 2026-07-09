from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CASE_ORDER = [
    "homogeneous_control",
    "moderate_group_heterogeneity",
    "extreme_uneven_groups",
]
CASE_LABELS = {
    "homogeneous_control": "Homogeneous",
    "moderate_group_heterogeneity": "Moderate",
    "extreme_uneven_groups": "Extreme",
}
METHOD_ORDER = ["fixed_scalar", "fixed_grouped", "online_scalar", "online_grouped"]
METHOD_LABELS = {
    "fixed_scalar": "Fixed scalar",
    "fixed_grouped": "Fixed grouped",
    "online_scalar": "Online scalar",
    "online_grouped": "Online grouped",
}
COLORS = {
    "fixed_scalar": "#D55E00",
    "fixed_grouped": "#007C83",
    "online_scalar": "#E69F00",
    "online_grouped": "#56B4E9",
}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D7DBDD", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def plot_summary(summary: list[dict[str, str]], outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7))
    width = 0.19
    x = np.arange(len(CASE_ORDER))
    for method_index, method in enumerate(METHOD_ORDER):
        method_rows = {
            row["case"]: row for row in summary if row["method"] == method
        }
        offset = (method_index - 1.5) * width
        convergence = [100 * float(method_rows[case]["convergence_rate"]) for case in CASE_ORDER]
        iterations = [float(method_rows[case]["mean_iters"]) for case in CASE_ORDER]
        elapsed = [1000 * float(method_rows[case]["median_elapsed_sec"]) for case in CASE_ORDER]
        axes[0].bar(x + offset, convergence, width, color=COLORS[method], label=METHOD_LABELS[method])
        axes[1].bar(x + offset, iterations, width, color=COLORS[method])
        axes[2].bar(x + offset, elapsed, width, color=COLORS[method])

    labels = [CASE_LABELS[case] for case in CASE_ORDER]
    for ax in axes:
        ax.set_xticks(x, labels, rotation=12)
        style(ax)
    axes[0].set_ylabel("Held-out convergence rate (%)")
    axes[0].set_ylim(0, 108)
    axes[1].set_ylabel("Mean iterations")
    axes[2].set_ylabel("Median solve time (ms)")
    axes[0].set_title("Convergence")
    axes[1].set_title("Iterations")
    axes[2].set_title("Wall Time")
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Held-Out Performance on 20 Unseen Seeds per Case", y=1.12, fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "report_heldout_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_extreme_fixed(rows: list[dict[str, str]], outdir: Path) -> None:
    subset = [
        row
        for row in rows
        if row["case"] == "extreme_uneven_groups"
        and row["method"] in {"fixed_scalar", "fixed_grouped"}
    ]
    seeds = sorted({int(row["seed"]) for row in subset})
    by_key = {(int(row["seed"]), row["method"]): row for row in subset}
    x = np.arange(len(seeds))
    width = 0.38
    scalar = [int(by_key[(seed, "fixed_scalar")]["iters"]) for seed in seeds]
    grouped = [int(by_key[(seed, "fixed_grouped")]["iters"]) for seed in seeds]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x - width / 2, scalar, width, color=COLORS["fixed_scalar"], label="Frozen scalar rho")
    ax.bar(x + width / 2, grouped, width, color=COLORS["fixed_grouped"], label="Frozen grouped rho")
    ax.axhline(300, color="#555555", linestyle="--", linewidth=1, label="Iteration cap")
    ax.set_xticks(x, seeds, rotation=45)
    ax.set_xlabel("Unseen test seed")
    ax.set_ylabel("Iterations")
    ax.set_title("Extreme Case: Frozen Configurations on Held-Out Seeds", pad=52)
    ax.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
    )
    style(ax)
    fig.tight_layout()
    fig.savefig(outdir / "report_extreme_heldout_iterations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_tuning_time(tuning: list[dict[str, str]], outdir: Path) -> None:
    totals = {}
    for row in tuning:
        key = (row["case"], row["method"])
        totals[key] = totals.get(key, 0.0) + float(row["tuning_elapsed_sec"])
    x = np.arange(len(CASE_ORDER))
    width = 0.34
    scalar = [totals[(case, "fixed_scalar")] for case in CASE_ORDER]
    grouped = [totals[(case, "fixed_grouped")] for case in CASE_ORDER]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(x - width / 2, scalar, width, color=COLORS["fixed_scalar"], label="Scalar: 17 candidates")
    ax.bar(x + width / 2, grouped, width, color=COLORS["fixed_grouped"], label="Grouped: 17 candidates")
    ax.set_xticks(x, [CASE_LABELS[case] for case in CASE_ORDER])
    ax.set_ylabel("Total tuning time (seconds)")
    ax.set_title("Equal Candidate-Evaluation Budget on 10 Training Seeds")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(outdir / "report_tuning_time.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    plot_summary(load_csv(args.result_dir / "test_summary.csv"), args.result_dir)
    plot_extreme_fixed(load_csv(args.result_dir / "test_results.csv"), args.result_dir)
    plot_tuning_time(load_csv(args.result_dir / "tuning_results.csv"), args.result_dir)


if __name__ == "__main__":
    main()
