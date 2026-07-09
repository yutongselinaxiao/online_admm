from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    300: ROOT / "quadratic_rho_heldout" / "20260621_equal_budget_final" / "test_summary.csv",
    500: ROOT / "quadratic_rho_online" / "20260621_extreme_online_500" / "summary.csv",
    1000: ROOT / "quadratic_rho_online" / "20260621_extreme_online_1000" / "summary.csv",
    2000: ROOT / "quadratic_rho_online" / "20260621_extreme_online_2000" / "summary.csv",
}
OUTPUT = ROOT / "quadratic_rho_online" / "20260621_extreme_online_2000" / "online_cap_sweep.png"


def rows(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    values = {}
    for cap, path in SOURCES.items():
        selected = [row for row in rows(path) if row["method"] in {"online_scalar", "online_grouped"}]
        if "case" in selected[0]:
            selected = [row for row in selected if row["case"] == "extreme_uneven_groups"]
        values[cap] = {row["method"]: row for row in selected}

    caps = sorted(values)
    colors = {"online_scalar": "#D55E00", "online_grouped": "#007C83"}
    labels = {"online_scalar": "Online scalar", "online_grouped": "Online grouped"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for method in ["online_scalar", "online_grouped"]:
        convergence = [int(values[cap][method]["converged"]) for cap in caps]
        gaps = [float(values[cap][method]["median_final_gap"]) for cap in caps]
        axes[0].plot(caps, convergence, marker="o", linewidth=2, color=colors[method], label=labels[method])
        axes[1].plot(caps, gaps, marker="o", linewidth=2, color=colors[method], label=labels[method])
    axes[0].set_ylabel("Converged seeds out of 20")
    axes[0].set_ylim(-0.3, 20.7)
    axes[0].set_title("Convergence")
    axes[1].set_yscale("log")
    axes[1].axhline(1e-6, color="#555555", linestyle="--", linewidth=1, label="Tolerance")
    axes[1].set_ylabel("Median final objective gap")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("Iteration cap")
        ax.set_xticks(caps)
        ax.grid(axis="y", color="#D7DBDD", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("Extreme Online-Only Iteration Sweep", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
