from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reports" / "vector_rho" / "assets"
SCALAR = "#D55E00"
GROUPED = "#007C83"
GRID = "#D7DBDD"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def cap_sensitivity() -> None:
    sources = {
        150: ROOT / "quadratic_rho_experiments" / "20260621_reference_oracle_final" / "case_summary.csv",
        300: ROOT / "quadratic_rho_experiments" / "20260621_reference_oracle_300" / "case_summary.csv",
        500: ROOT / "quadratic_rho_experiments" / "20260621_extreme_oracle_500" / "case_summary.csv",
    }
    values = {}
    for cap, path in sources.items():
        row = next(row for row in read_csv(path) if row["case"] == "extreme_uneven_groups")
        values[cap] = row

    caps = np.asarray(sorted(values))
    scalar_conv = [int(values[cap]["scalar_converged"]) for cap in caps]
    grouped_conv = [int(values[cap]["grouped_converged"]) for cap in caps]
    scalar_iters = [float(values[cap]["mean_scalar_iters"]) for cap in caps]
    grouped_iters = [float(values[cap]["mean_grouped_iters"]) for cap in caps]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    axes[0].plot(caps, scalar_conv, color=SCALAR, marker="o", linewidth=2, label="Scalar")
    axes[0].plot(caps, grouped_conv, color=GROUPED, marker="o", linewidth=2, label="Grouped")
    axes[0].set_ylabel("Converged trials out of 10")
    axes[0].set_ylim(-0.3, 10.7)
    axes[0].set_title("Convergence vs. Iteration Cap")

    axes[1].plot(caps, scalar_iters, color=SCALAR, marker="o", linewidth=2, label="Scalar")
    axes[1].plot(caps, grouped_iters, color=GROUPED, marker="o", linewidth=2, label="Grouped")
    axes[1].set_ylabel("Mean capped iterations")
    axes[1].set_title("Iteration Cost vs. Cap")

    for ax in axes:
        ax.set_xlabel("Iteration cap")
        ax.set_xticks(caps)
        style(ax)
    axes[0].legend(frameon=False)
    fig.suptitle("Extreme-Case Oracle Sensitivity", fontsize=14)
    fig.tight_layout()
    fig.savefig(ASSETS / "oracle_cap_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def heldout_fixed_summary() -> None:
    rows = read_csv(
        ROOT / "quadratic_rho_heldout" / "20260621_equal_budget_final" / "test_summary.csv"
    )
    cases = ["homogeneous_control", "moderate_group_heterogeneity", "extreme_uneven_groups"]
    labels = ["Homogeneous", "Moderate", "Extreme"]
    methods = ["fixed_scalar", "fixed_grouped"]
    by_key = {(row["case"], row["method"]): row for row in rows}
    x = np.arange(len(cases))
    width = 0.34
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
    for index, method in enumerate(methods):
        offset = (-0.5 if index == 0 else 0.5) * width
        color = SCALAR if method == "fixed_scalar" else GROUPED
        label = "Scalar" if method == "fixed_scalar" else "Grouped"
        conv = [100 * float(by_key[(case, method)]["convergence_rate"]) for case in cases]
        iters = [float(by_key[(case, method)]["mean_iters"]) for case in cases]
        wall = [1000 * float(by_key[(case, method)]["median_elapsed_sec"]) for case in cases]
        axes[0].bar(x + offset, conv, width, color=color, label=label)
        axes[1].bar(x + offset, iters, width, color=color)
        axes[2].bar(x + offset, wall, width, color=color)
    titles = ["Convergence", "Iterations", "Wall Time"]
    ylabels = ["Rate (%)", "Mean iterations", "Median milliseconds"]
    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_xticks(x, labels, rotation=12)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        style(ax)
    axes[0].set_ylim(0, 108)
    axes[0].legend(frameon=False)
    fig.suptitle("Frozen Configurations on 20 Unseen Seeds", fontsize=14)
    fig.tight_layout()
    fig.savefig(ASSETS / "heldout_fixed_summary.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    cap_sensitivity()
    heldout_fixed_summary()


if __name__ == "__main__":
    main()
