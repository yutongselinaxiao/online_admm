from __future__ import annotations

import ast
import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "quadratic_rho_online" / "20260621_extreme_online_2000"
ASSETS = ROOT / "reports" / "online_rho" / "assets"
SCALAR = "#D55E00"
GROUPED = "#007C83"
GRID = "#D7DBDD"


def load_results() -> list[dict[str, object]]:
    rows = []
    with (SOURCE_DIR / "results.csv").open(newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    **raw,
                    "seed": int(raw["seed"]),
                    "iters": int(raw["iters"]),
                    "converged": raw["converged"] == "True",
                    "gap": float(raw["final_rel_obj_gap"]),
                    "rhos": tuple(ast.literal_eval(raw["final_rhos"])),
                }
            )
    return rows


def style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def per_seed_outcomes(rows: list[dict[str, object]]) -> None:
    seeds = sorted({int(row["seed"]) for row in rows})
    by_key = {(int(row["seed"]), str(row["method"])): row for row in rows}
    x = np.arange(len(seeds))
    width = 0.38
    scalar_iters = [int(by_key[(seed, "online_scalar")]["iters"]) for seed in seeds]
    grouped_iters = [int(by_key[(seed, "online_grouped")]["iters"]) for seed in seeds]
    scalar_gaps = [float(by_key[(seed, "online_scalar")]["gap"]) for seed in seeds]
    grouped_gaps = [float(by_key[(seed, "online_grouped")]["gap"]) for seed in seeds]

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.0), sharex=True)
    axes[0].bar(x - width / 2, scalar_iters, width, color=SCALAR, label="Online scalar")
    axes[0].bar(x + width / 2, grouped_iters, width, color=GROUPED, label="Online grouped")
    axes[0].axhline(2000, color="#555555", linestyle="--", linewidth=1, label="Iteration cap")
    axes[0].set_ylabel("Iterations")
    axes[0].set_title("Iterations to Tolerance")
    handles, labels = axes[0].get_legend_handles_labels()

    for index, (scalar_gap, grouped_gap) in enumerate(zip(scalar_gaps, grouped_gaps)):
        axes[1].plot([index, index], [scalar_gap, grouped_gap], color="#B2BABB", linewidth=0.8)
    axes[1].scatter(x - 0.08, scalar_gaps, color=SCALAR, label="Online scalar", zorder=3)
    axes[1].scatter(x + 0.08, grouped_gaps, color=GROUPED, label="Online grouped", zorder=3)
    axes[1].axhline(1e-6, color="#555555", linestyle="--", linewidth=1, label="Tolerance")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Final relative objective gap")
    axes[1].set_xlabel("Unseen test seed")
    axes[1].set_title("Final Accuracy")
    axes[1].legend(frameon=False, ncol=3)
    axes[1].set_xticks(x, seeds, rotation=45)
    for ax in axes:
        style(ax)
    fig.suptitle("Extreme Online Adaptive Results at 2,000 Iterations", fontsize=14, y=0.995)
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.95))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(ASSETS / "online_2000_per_seed.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def final_rhos(rows: list[dict[str, object]]) -> None:
    scalar_rows = sorted(
        [row for row in rows if row["method"] == "online_scalar"], key=lambda row: row["seed"]
    )
    grouped_rows = sorted(
        [row for row in rows if row["method"] == "online_grouped"], key=lambda row: row["seed"]
    )
    seeds = [row["seed"] for row in scalar_rows]
    scalar = [row["rhos"][0] for row in scalar_rows]
    grouped = np.asarray([row["rhos"] for row in grouped_rows], dtype=float)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.plot(seeds, scalar, marker="x", linestyle="--", color="#333333", label="Scalar rho")
    colors_by_group = ["#56B4E9", "#009E73", "#CC79A7"]
    for group in range(3):
        ax.plot(
            seeds,
            grouped[:, group],
            marker="o",
            linewidth=1.7,
            color=colors_by_group[group],
            label=f"Grouped rho {group}",
        )
    ax.set_yscale("log")
    ax.set_xticks(seeds, seeds, rotation=45)
    ax.set_xlabel("Unseen test seed")
    ax.set_ylabel("Final adapted rho")
    ax.set_title("Final Online Penalties at Cap 2,000")
    ax.legend(frameon=False, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(ASSETS / "online_2000_final_rhos.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE_DIR / "online_cap_sweep.png", ASSETS / "online_cap_sweep.png")
    rows = load_results()
    per_seed_outcomes(rows)
    final_rhos(rows)


if __name__ == "__main__":
    main()
