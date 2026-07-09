from __future__ import annotations

import argparse
import ast
import csv
import json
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
SCALAR_COLOR = "#D55E00"
GROUPED_COLOR = "#007C83"
GRID_COLOR = "#D7DBDD"


def load_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, object] = dict(raw)
            for key in [
                "trial",
                "scalar_iters",
                "grouped_iters",
            ]:
                row[key] = int(raw[key])
            for key in [
                "best_scalar_rho",
                "scalar_rel_obj_gap",
                "grouped_rel_obj_gap",
            ]:
                row[key] = float(raw[key])
            row["scalar_converged"] = raw["scalar_converged"] == "True"
            row["grouped_converged"] = raw["grouped_converged"] == "True"
            row["best_group_rhos"] = tuple(ast.literal_eval(raw["best_group_rhos"]))
            rows.append(row)
    return rows


def style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def available_cases(rows: list[dict[str, object]]) -> list[str]:
    present = {str(row["case"]) for row in rows}
    return [case for case in CASE_ORDER if case in present]


def plot_iterations(rows: list[dict[str, object]], outdir: Path, iteration_cap: int) -> None:
    cases = available_cases(rows)
    fig, axes = plt.subplots(1, len(cases), figsize=(4.8 * len(cases), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.38
    for ax, case in zip(axes, cases):
        case_rows = [row for row in rows if row["case"] == case]
        trials = np.asarray([row["trial"] for row in case_rows])
        scalar = np.asarray([row["scalar_iters"] for row in case_rows])
        grouped = np.asarray([row["grouped_iters"] for row in case_rows])
        ax.bar(trials - width / 2, scalar, width, color=SCALAR_COLOR, label="Scalar")
        ax.bar(trials + width / 2, grouped, width, color=GROUPED_COLOR, label="Grouped")
        ax.axhline(
            iteration_cap,
            color="#555555",
            linestyle="--",
            linewidth=1,
            label="Iteration cap",
        )
        ax.set_title(CASE_LABELS[case])
        ax.set_xlabel("Trial")
        ax.set_xticks(trials)
        style_axis(ax)
    axes[0].set_ylabel("Iterations")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, frameon=False
    )
    fig.suptitle(
        "Oracle Fixed-Rho Iterations to Relative Objective Gap <= 1e-6",
        y=0.99,
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(outdir / "report_iterations_by_trial.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(rows: list[dict[str, object]], outdir: Path, iteration_cap: int) -> None:
    cases = available_cases(rows)
    scalar = []
    grouped = []
    for case in cases:
        case_rows = [row for row in rows if row["case"] == case]
        scalar.append(sum(bool(row["scalar_converged"]) for row in case_rows))
        grouped.append(sum(bool(row["grouped_converged"]) for row in case_rows))

    x = np.arange(len(cases))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    scalar_bars = ax.bar(x - width / 2, scalar, width, color=SCALAR_COLOR, label="Scalar")
    grouped_bars = ax.bar(x + width / 2, grouped, width, color=GROUPED_COLOR, label="Grouped")
    ax.bar_label(scalar_bars, padding=3)
    ax.bar_label(grouped_bars, padding=3)
    ax.set_xticks(x, [CASE_LABELS[case] for case in cases])
    ax.set_ylabel("Converged trials out of 10")
    ax.set_ylim(0, 11)
    ax.set_title(f"Convergence at the {iteration_cap}-Iteration Cap")
    ax.legend(frameon=False, ncol=2)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(outdir / "report_convergence_by_case.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_objective_gaps(rows: list[dict[str, object]], outdir: Path) -> None:
    cases = available_cases(rows)
    fig, axes = plt.subplots(1, len(cases), figsize=(4.8 * len(cases), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, case in zip(axes, cases):
        case_rows = [row for row in rows if row["case"] == case]
        trials = np.asarray([row["trial"] for row in case_rows])
        scalar = np.asarray([row["scalar_rel_obj_gap"] for row in case_rows])
        grouped = np.asarray([row["grouped_rel_obj_gap"] for row in case_rows])
        for trial, scalar_gap, grouped_gap in zip(trials, scalar, grouped):
            ax.plot([trial, trial], [scalar_gap, grouped_gap], color="#A7AAAC", linewidth=1)
        ax.scatter(trials - 0.08, scalar, color=SCALAR_COLOR, label="Scalar", zorder=3)
        ax.scatter(trials + 0.08, grouped, color=GROUPED_COLOR, label="Grouped", zorder=3)
        ax.axhline(1e-6, color="#555555", linestyle="--", linewidth=1, label="Tolerance")
        ax.set_yscale("log")
        ax.set_title(CASE_LABELS[case])
        ax.set_xlabel("Trial")
        ax.set_xticks(trials)
        style_axis(ax)
    axes[0].set_ylabel("Final relative objective gap")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, frameon=False
    )
    fig.suptitle(
        "Final Accuracy Against the Independent Reference Solution", y=0.99, fontsize=14
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(outdir / "report_final_objective_gap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_extreme_rhos(rows: list[dict[str, object]], outdir: Path) -> None:
    case_rows = [row for row in rows if row["case"] == "extreme_uneven_groups"]
    trials = np.asarray([row["trial"] for row in case_rows])
    scalar = np.asarray([row["best_scalar_rho"] for row in case_rows])
    grouped = np.asarray([row["best_group_rhos"] for row in case_rows], dtype=float)

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(trials, scalar, color="#333333", marker="x", linestyle="--", label="Best scalar rho")
    colors = ["#56B4E9", "#009E73", "#CC79A7"]
    for group in range(3):
        ax.plot(
            trials,
            grouped[:, group],
            color=colors[group],
            marker="o",
            linewidth=1.8,
            label=f"Grouped rho {group}",
        )
    ax.set_yscale("log")
    ax.set_xticks(trials)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Selected rho")
    ax.set_title("Selected Penalties in the Extreme-Heterogeneity Case")
    ax.legend(frameon=False, ncol=2)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(outdir / "report_extreme_selected_rhos.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.result_dir / "trial_results.csv")
    with (args.result_dir / "config.json").open() as handle:
        iteration_cap = int(json.load(handle)["max_iters"])
    plot_iterations(rows, args.result_dir, iteration_cap)
    plot_convergence(rows, args.result_dir, iteration_cap)
    plot_objective_gaps(rows, args.result_dir)
    plot_extreme_rhos(rows, args.result_dir)


if __name__ == "__main__":
    main()
