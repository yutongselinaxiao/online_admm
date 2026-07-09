from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - tqdm is optional
    tqdm = None

from exact_grad.quadratic_admm_jax_and_np import (
    generate_vectorrho_friendly_dataset,
)
from vector_admm.vector_rho_quadratic_admm import ADMMState, admm_one_step


def _admm_step_with_metrics(A, b, state, u):
    next_state, logs = admm_one_step(A, b, state, u)
    residual = A @ next_state.y - b
    current_obj = 0.5 * jnp.vdot(residual, residual).real
    gradient = A.T @ residual
    y_norm_sq = jnp.vdot(next_state.y, next_state.y).real
    multiplier = jnp.maximum(
        0.0,
        -jnp.vdot(next_state.y, gradient).real / jnp.maximum(y_norm_sq, 1e-30),
    )
    multiplier = jnp.where(jnp.sqrt(y_norm_sq) < 1.0 - 1e-8, 0.0, multiplier)
    kkt_scale = jnp.maximum(1.0, jnp.linalg.norm(A.T @ b))
    kkt_error = jnp.linalg.norm(gradient + multiplier * next_state.y) / kkt_scale
    return next_state, logs, current_obj, kkt_error


admm_step_with_metrics_compiled = jax.jit(_admm_step_with_metrics)


@dataclass(frozen=True)
class CaseSpec:
    name: str
    scales: tuple[float, float, float]
    corrs: tuple[float, float, float]
    fracs: tuple[float, float, float]
    x_scales: tuple[float, float, float] = (0.1, 1.0, 5.0)
    noise: float = 0.1


@dataclass
class RunResult:
    method: str
    rho_values: tuple[float, ...]
    iters: int
    converged: bool
    final_obj: float
    final_r_norm: float
    final_s_norm: float
    final_worst_group_r: float
    final_worst_group_s: float
    final_rel_obj_gap: float
    final_kkt_error: float
    r_group_hist: list[list[float]]
    s_group_hist: list[list[float]]
    obj_hist: list[float]


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def default_cases() -> list[CaseSpec]:
    return [
        CaseSpec(
            name="homogeneous_control",
            scales=(1.0, 1.0, 1.0),
            corrs=(0.2, 0.2, 0.2),
            fracs=(0.2, 0.4, 0.4),
            noise=0.1,
        ),
        CaseSpec(
            name="mild_negative_control",
            scales=(0.5, 1.0, 2.0),
            corrs=(0.2, 0.2, 0.2),
            fracs=(0.3, 0.4, 0.3),
            noise=0.05,
        ),
        CaseSpec(
            name="moderate_group_heterogeneity",
            scales=(0.05, 1.0, 20.0),
            corrs=(0.9, 0.2, 0.9),
            fracs=(0.3, 0.4, 0.3),
            noise=0.05,
        ),
        CaseSpec(
            name="extreme_uneven_groups",
            scales=(1e-4, 1.0, 1e4),
            corrs=(0.2, 0.2, 0.2),
            fracs=(0.2, 0.4, 0.4),
            noise=0.1,
        ),
        CaseSpec(
            name="extreme_uneven_highcorr",
            scales=(1e-4, 1.0, 1e4),
            corrs=(0.9, 0.9, 0.9),
            fracs=(0.2, 0.4, 0.4),
            noise=0.1,
        ),
    ]


def group_norms(vec: jnp.ndarray, group_ids: jnp.ndarray, num_groups: int) -> list[float]:
    values = []
    for group in range(num_groups):
        mask = group_ids == group
        values.append(float(jnp.linalg.norm(vec[mask])))
    return values


def objective(A: jnp.ndarray, b: jnp.ndarray, x: jnp.ndarray) -> float:
    residual = A @ x - b
    return float(0.5 * jnp.vdot(residual, residual).real)


def solve_ball_constrained_least_squares(
    A: jnp.ndarray, b: jnp.ndarray
) -> tuple[jnp.ndarray, float]:
    """Solve the Euclidean-ball trust-region problem independently of ADMM."""
    A_np = np.asarray(A, dtype=np.float64)
    b_np = np.asarray(b, dtype=np.float64)
    left, singular_values, right_t = np.linalg.svd(A_np, full_matrices=False)
    projected_b = left.T @ b_np
    linear_coeffs = singular_values * projected_b
    eigvals = singular_values * singular_values
    svd_tol = (
        np.finfo(np.float64).eps
        * max(A_np.shape)
        * max(singular_values[0], 1.0)
    )
    denominator = np.where(singular_values > svd_tol, singular_values, np.inf)
    unconstrained = right_t.T @ (projected_b / denominator)

    if np.linalg.norm(unconstrained) <= 1.0 + 1e-12:
        solution = unconstrained
    else:
        def norm_at(multiplier: float) -> float:
            return float(np.linalg.norm(linear_coeffs / (eigvals + multiplier)))

        lower, upper = 0.0, max(1.0, eigvals[-1])
        while norm_at(upper) > 1.0:
            upper *= 2.0
        for _ in range(100):
            midpoint = 0.5 * (lower + upper)
            if norm_at(midpoint) > 1.0:
                lower = midpoint
            else:
                upper = midpoint
        multiplier = upper
        solution = right_t.T @ (linear_coeffs / (eigvals + multiplier))

    residual = A_np @ solution - b_np
    optimum = 0.5 * float(residual @ residual)
    return jnp.asarray(solution, dtype=A.dtype), optimum


def normalized_kkt_error(A: jnp.ndarray, b: jnp.ndarray, y: jnp.ndarray) -> float:
    """Rho-independent KKT stationarity certificate for a feasible y."""
    gradient = A.T @ (A @ y - b)
    y_norm = float(jnp.linalg.norm(y))
    if y_norm < 1.0 - 1e-8:
        multiplier = 0.0
    else:
        multiplier = max(
            0.0,
            -float(jnp.vdot(y, gradient).real) / max(y_norm * y_norm, 1e-30),
        )
    stationarity = jnp.linalg.norm(gradient + multiplier * y)
    scale = max(1.0, float(jnp.linalg.norm(A.T @ b)))
    return float(stationarity) / scale


def run_fixed_metric_admm(
    A: jnp.ndarray,
    b: jnp.ndarray,
    rho_by_coord: jnp.ndarray,
    group_ids: jnp.ndarray,
    *,
    max_iters: int,
    tol_stat: float,
    tol_feas: float,
    step_size: float,
    reference_obj: float,
    tol_obj_gap: float,
) -> RunResult:
    n = A.shape[1]
    num_groups = int(jnp.max(group_ids)) + 1
    group_ids_np = np.asarray(group_ids)
    group_indices = [np.flatnonzero(group_ids_np == group) for group in range(num_groups)]
    state = ADMMState(jnp.zeros(n), jnp.zeros(n), jnp.zeros(n))
    u = jnp.log(jnp.clip(rho_by_coord, 1e-12, None))

    r_group_hist: list[list[float]] = []
    s_group_hist: list[list[float]] = []
    obj_hist: list[float] = []
    final_r = jnp.zeros(n)
    final_s = jnp.zeros(n)
    converged = False
    final_rel_obj_gap = math.inf
    final_kkt_error = math.inf

    for k in range(max_iters):
        state, logs, current_obj_device, kkt_error_device = admm_step_with_metrics_compiled(
            A, b, state, u
        )
        final_r = logs["r"]
        final_s = logs["s"]
        r_np, s_np, current_obj, final_kkt_error = jax.device_get(
            (final_r, final_s, current_obj_device, kkt_error_device)
        )
        r_group_hist.append([float(np.linalg.norm(r_np[idx])) for idx in group_indices])
        s_group_hist.append([float(np.linalg.norm(s_np[idx])) for idx in group_indices])
        current_obj = float(current_obj)
        final_kkt_error = float(final_kkt_error)
        obj_hist.append(current_obj)
        final_rel_obj_gap = abs(current_obj - reference_obj) / max(1.0, abs(reference_obj))

        # The feasible y iterate is judged against an independently computed
        # optimum. This criterion is identical for scalar and vector rho.
        if final_rel_obj_gap <= tol_obj_gap:
            converged = True
            break

    iters = k + 1
    final_r_groups = r_group_hist[-1] if r_group_hist else [math.inf] * num_groups
    final_s_groups = s_group_hist[-1] if s_group_hist else [math.inf] * num_groups
    unique_rhos = tuple(float(x) for x in np.unique(np.asarray(rho_by_coord)))

    return RunResult(
        method="fixed_metric",
        rho_values=unique_rhos,
        iters=iters,
        converged=converged,
        final_obj=obj_hist[-1] if obj_hist else math.inf,
        final_r_norm=float(jnp.linalg.norm(final_r)),
        final_s_norm=float(jnp.linalg.norm(final_s)),
        final_worst_group_r=max(final_r_groups),
        final_worst_group_s=max(final_s_groups),
        final_rel_obj_gap=final_rel_obj_gap,
        final_kkt_error=final_kkt_error,
        r_group_hist=r_group_hist,
        s_group_hist=s_group_hist,
        obj_hist=obj_hist,
    )


def result_key(result: RunResult) -> tuple[int, int, float, float]:
    return (
        0 if result.converged else 1,
        result.iters,
        result.final_rel_obj_gap,
        result.final_kkt_error,
    )


def expand_group_rhos(group_rhos: Iterable[float], group_ids: jnp.ndarray) -> jnp.ndarray:
    rhos = jnp.asarray(tuple(group_rhos), dtype=jnp.float64)
    return rhos[group_ids]


def selected_group_combinations(
    group_grid: list[float],
    scalar_grid: list[float],
    num_groups: int,
    max_group_combos: int,
    seed: int,
) -> list[tuple[float, ...]]:
    all_combos = list(itertools.product(group_grid, repeat=num_groups))
    scalar_combos = [tuple([rho] * num_groups) for rho in scalar_grid]
    if max_group_combos <= 0:
        return list(dict.fromkeys(all_combos + scalar_combos))

    selected: list[tuple[float, ...]] = []
    seen: set[tuple[float, ...]] = set()

    def add(combo: tuple[float, ...]) -> None:
        if combo not in seen and len(selected) < max_group_combos:
            selected.append(combo)
            seen.add(combo)

    # Always include scalar-like grouped choices, so the grouped search has
    # a fair fallback that can mimic scalar rho.
    for rho in scalar_grid:
        add(tuple([rho] * num_groups))

    # Include a few monotone/extreme patterns that often matter for scaled groups.
    low, high = group_grid[0], group_grid[-1]
    mid = group_grid[len(group_grid) // 2]
    for combo in [
        tuple([low] * num_groups),
        tuple([mid] * num_groups),
        tuple([high] * num_groups),
        tuple(group_grid[:num_groups]),
        tuple(reversed(group_grid[-num_groups:])),
        tuple([low, mid, high][:num_groups]),
        tuple([high, mid, low][:num_groups]),
    ]:
        if len(combo) == num_groups:
            add(tuple(float(x) for x in combo))

    rng = np.random.default_rng(seed)
    remaining = [combo for combo in all_combos if combo not in seen]
    rng.shuffle(remaining)
    for combo in remaining:
        add(combo)
        if len(selected) >= max_group_combos:
            break

    return selected


def search_best_scalar(
    A: jnp.ndarray,
    b: jnp.ndarray,
    group_ids: jnp.ndarray,
    rho_grid: list[float],
    args: argparse.Namespace,
    *,
    desc: str = "scalar grid",
) -> RunResult:
    best: RunResult | None = None
    iterator = rho_grid
    if args.progress and tqdm is not None:
        iterator = tqdm(rho_grid, desc=desc, leave=False)
    for rho in iterator:
        result = run_fixed_metric_admm(
            A,
            b,
            jnp.full((A.shape[1],), rho, dtype=jnp.float64),
            group_ids,
            max_iters=args.max_iters,
            tol_stat=args.tol_stat,
            tol_feas=args.tol_feas,
            step_size=args.step_size,
            reference_obj=args._reference_obj,
            tol_obj_gap=args.tol_obj_gap,
        )
        result.method = "oracle_scalar"
        result.rho_values = (float(rho),)
        if best is None or result_key(result) < result_key(best):
            best = result
    assert best is not None
    return best


def search_best_grouped(
    A: jnp.ndarray,
    b: jnp.ndarray,
    group_ids: jnp.ndarray,
    group_grid: list[float],
    scalar_grid: list[float],
    args: argparse.Namespace,
    *,
    desc: str = "grouped grid",
) -> RunResult:
    num_groups = int(jnp.max(group_ids)) + 1
    best: RunResult | None = None
    combos = selected_group_combinations(
        group_grid,
        scalar_grid,
        num_groups,
        args.max_group_combos,
        args.seed + getattr(args, "_current_trial_for_sampling", 0),
    )
    iterator = combos
    if args.progress and tqdm is not None:
        iterator = tqdm(combos, desc=desc, leave=False)
    for group_rhos in iterator:
        result = run_fixed_metric_admm(
            A,
            b,
            expand_group_rhos(group_rhos, group_ids),
            group_ids,
            max_iters=args.max_iters,
            tol_stat=args.tol_stat,
            tol_feas=args.tol_feas,
            step_size=args.step_size,
            reference_obj=args._reference_obj,
            tol_obj_gap=args.tol_obj_gap,
        )
        result.method = "oracle_grouped"
        result.rho_values = tuple(float(x) for x in group_rhos)
        if best is None or result_key(result) < result_key(best):
            best = result
    assert best is not None
    return best


def write_group_history_plot(
    outdir: str,
    case_name: str,
    trial: int,
    scalar: RunResult,
    grouped: RunResult,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional plotting dependency
        print(f"[warn] matplotlib unavailable, skipping plots: {exc}")
        return

    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, result, title in [
        (axes[0], scalar, f"best scalar rho={scalar.rho_values[0]:.2g}"),
        (axes[1], grouped, f"best grouped rho={grouped.rho_values}"),
    ]:
        hist = np.asarray(result.r_group_hist, dtype=float)
        for group in range(hist.shape[1]):
            ax.plot(hist[:, group], label=f"group {group}")
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("per-group primal residual norm")
    axes[1].legend(loc="best")
    fig.suptitle(f"{case_name}, trial {trial}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{case_name}_trial{trial:03d}_group_residuals.png"), dpi=180)
    plt.close(fig)


def run_case_trial(
    case: CaseSpec,
    trial: int,
    args: argparse.Namespace,
    rho_grid: list[float],
    group_grid: list[float],
) -> dict[str, object]:
    key = jax.random.PRNGKey(args.seed + trial)
    A, b, x_true, meta = generate_vectorrho_friendly_dataset(
        key,
        m=args.m,
        n=args.n,
        noise_level=case.noise,
        scales=case.scales,
        corrs=case.corrs,
        fracs=case.fracs,
        x_scales=case.x_scales,
    )
    A = A.astype(jnp.float64)
    b = b.astype(jnp.float64)
    x_true = x_true.astype(jnp.float64)
    group_ids = jnp.asarray(meta["group_ids"])
    args._current_trial_for_sampling = trial
    reference_x, reference_obj = solve_ball_constrained_least_squares(A, b)
    args._reference_obj = reference_obj

    scalar = search_best_scalar(
        A,
        b,
        group_ids,
        rho_grid,
        args,
        desc=f"{case.name} t{trial} scalar",
    )
    grouped = search_best_grouped(
        A,
        b,
        group_ids,
        group_grid,
        rho_grid,
        args,
        desc=f"{case.name} t{trial} grouped",
    )

    if args.plot:
        write_group_history_plot(args.outdir, case.name, trial, scalar, grouped)

    iter_delta = scalar.iters - grouped.iters
    iter_ratio = scalar.iters / max(grouped.iters, 1)
    winner = "grouped" if result_key(grouped) < result_key(scalar) else "scalar"

    support = jnp.asarray(meta["support"])
    support_counts = [
        int(jnp.sum(group_ids[support] == group)) for group in range(3)
    ]
    group_column_norm_ranges = []
    for group in range(3):
        norms = jnp.linalg.norm(A[:, group_ids == group], axis=0)
        group_column_norm_ranges.append([float(jnp.min(norms)), float(jnp.max(norms))])
    signal_norm = float(jnp.linalg.norm(A @ x_true))
    noise_norm = float(jnp.linalg.norm(b - A @ x_true))
    eigvals = jnp.linalg.eigvalsh(A.T @ A)
    positive_eigs = eigvals[eigvals > max(float(eigvals[-1]) * 1e-14, 1e-30)]
    effective_condition = (
        float(eigvals[-1] / positive_eigs[0]) if positive_eigs.size else math.inf
    )

    row = {
        "case": case.name,
        "trial": trial,
        "winner": winner,
        "scalar_iters": scalar.iters,
        "grouped_iters": grouped.iters,
        "iter_delta_scalar_minus_grouped": iter_delta,
        "iter_ratio_scalar_over_grouped": iter_ratio,
        "scalar_converged": scalar.converged,
        "grouped_converged": grouped.converged,
        "best_scalar_rho": scalar.rho_values[0],
        "best_group_rhos": json.dumps(grouped.rho_values),
        "reference_obj": reference_obj,
        "scalar_obj": scalar.final_obj,
        "grouped_obj": grouped.final_obj,
        "scalar_rel_obj_gap": scalar.final_rel_obj_gap,
        "grouped_rel_obj_gap": grouped.final_rel_obj_gap,
        "scalar_kkt_error": scalar.final_kkt_error,
        "grouped_kkt_error": grouped.final_kkt_error,
        "scalar_worst_group_r": scalar.final_worst_group_r,
        "grouped_worst_group_r": grouped.final_worst_group_r,
        "scalar_worst_group_s": scalar.final_worst_group_s,
        "grouped_worst_group_s": grouped.final_worst_group_s,
        "scales": json.dumps(case.scales),
        "corrs": json.dumps(case.corrs),
        "fracs": json.dumps(case.fracs),
        "x_scales": json.dumps(case.x_scales),
        "support_counts": json.dumps(support_counts),
        "group_column_norm_ranges": json.dumps(group_column_norm_ranges),
        "signal_norm": signal_norm,
        "noise_norm": noise_norm,
        "snr": signal_norm / max(noise_norm, 1e-30),
        "effective_condition_ata": effective_condition,
        "reference_x_norm": float(jnp.linalg.norm(reference_x)),
    }
    return row


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary = []
    cases = sorted({str(row["case"]) for row in rows})
    for case in cases:
        case_rows = [row for row in rows if row["case"] == case]
        deltas = np.asarray([float(row["iter_delta_scalar_minus_grouped"]) for row in case_rows])
        ratios = np.asarray([float(row["iter_ratio_scalar_over_grouped"]) for row in case_rows])
        grouped_wins = sum(row["winner"] == "grouped" for row in case_rows)
        grouped_converged = sum(bool(row["grouped_converged"]) for row in case_rows)
        scalar_converged = sum(bool(row["scalar_converged"]) for row in case_rows)
        summary.append(
            {
                "case": case,
                "trials": len(case_rows),
                "grouped_wins": grouped_wins,
                "scalar_wins": len(case_rows) - grouped_wins,
                "grouped_converged": grouped_converged,
                "scalar_converged": scalar_converged,
                "mean_scalar_iters": float(
                    np.mean([float(row["scalar_iters"]) for row in case_rows])
                ),
                "mean_grouped_iters": float(
                    np.mean([float(row["grouped_iters"]) for row in case_rows])
                ),
                "mean_iter_delta_scalar_minus_grouped": float(deltas.mean()),
                "median_iter_delta_scalar_minus_grouped": float(np.median(deltas)),
                "mean_iter_ratio_scalar_over_grouped": float(ratios.mean()),
                "median_scalar_rel_obj_gap": float(
                    np.median([float(row["scalar_rel_obj_gap"]) for row in case_rows])
                ),
                "median_grouped_rel_obj_gap": float(
                    np.median([float(row["grouped_rel_obj_gap"]) for row in case_rows])
                ),
            }
        )
    return summary


def write_csv(path: str, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def setup_logging(outdir: str, *, console: bool = True) -> str:
    log_path = os.path.join(outdir, "run.log")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(console_handler)

    return log_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Oracle scalar-vs-grouped rho experiments for quadratic ADMM."
    )
    parser.add_argument("--m", type=int, default=200)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iters", type=int, default=300)
    parser.add_argument("--tol-stat", type=float, default=1e-4)
    parser.add_argument("--tol-feas", type=float, default=1e-6)
    parser.add_argument("--step-size", type=float, default=1e-2)
    parser.add_argument(
        "--tol-obj-gap",
        type=float,
        default=1e-6,
        help="Rho-independent relative objective-gap stopping tolerance.",
    )
    parser.add_argument(
        "--rho-grid",
        default="1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1,3,10,30,100,300,1e3,3e3,1e4",
        help="Comma-separated scalar rho grid.",
    )
    parser.add_argument(
        "--group-grid",
        default="1e-4,1e-2,1,1e2,1e4",
        help="Comma-separated grouped rho grid; exhaustive cartesian product is used.",
    )
    parser.add_argument(
        "--cases",
        default="all",
        help="Comma-separated case names, or 'all'.",
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(
            "quadratic_rho_experiments",
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        ),
    )
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--log-only",
        action="store_true",
        help="Write progress only to run.log; useful for detached Windows runs.",
    )
    parser.add_argument(
        "--max-group-combos",
        type=int,
        default=0,
        help=(
            "Maximum grouped-rho tuples to evaluate per trial. "
            "0 means the exhaustive grouped grid plus every scalar diagonal tuple."
        ),
    )
    parser.set_defaults(progress=True)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    log_path = setup_logging(args.outdir, console=not args.log_only)
    rho_grid = parse_float_list(args.rho_grid)
    group_grid = parse_float_list(args.group_grid)
    cases = default_cases()
    if args.cases != "all":
        wanted = {name.strip() for name in args.cases.split(",") if name.strip()}
        cases = [case for case in cases if case.name in wanted]
        missing = wanted - {case.name for case in cases}
        if missing:
            raise ValueError(f"Unknown case name(s): {sorted(missing)}")

    config = {
        **vars(args),
        "rho_grid": rho_grid,
        "group_grid": group_grid,
        "case_specs": [asdict(case) for case in cases],
    }
    with open(os.path.join(args.outdir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    logging.info("Writing outputs to %s", args.outdir)
    logging.info("Logging to %s", log_path)
    logging.info("rho grid size=%d values=%s", len(rho_grid), rho_grid)
    logging.info(
        "group grid size=%d, grouped Cartesian combinations per trial=%d",
        len(group_grid),
        len(group_grid) ** 3,
    )
    logging.info(
        "deterministic grouped search size=%d (including scalar diagonal tuples)",
        len(selected_group_combinations(group_grid, rho_grid, 3, 0, args.seed)),
    )
    if args.max_group_combos > 0:
        logging.info("max grouped combinations per trial=%d", args.max_group_combos)
    if args.progress and tqdm is None:
        logging.info("tqdm is unavailable; continuing with log-only progress.")

    rows: list[dict[str, object]] = []
    total = len(cases) * args.trials
    tasks = [(case, trial) for case in cases for trial in range(args.trials)]
    task_iter = tasks
    if args.progress and tqdm is not None:
        task_iter = tqdm(tasks, desc="case/trial", total=total)

    for done, (case, trial) in enumerate(task_iter, start=1):
        t0 = time.perf_counter()
        logging.info("[%d/%d] START case=%s trial=%d", done, total, case.name, trial)
        row = run_case_trial(case, trial, args, rho_grid, group_grid)
        rows.append(row)
        elapsed = time.perf_counter() - t0
        logging.info(
            "[%d/%d] DONE case=%s trial=%d winner=%s scalar_iters=%s grouped_iters=%s "
            "delta=%s scalar_rho=%s grouped_rhos=%s elapsed=%.2fs",
            done,
            total,
            case.name,
            trial,
            row["winner"],
            row["scalar_iters"],
            row["grouped_iters"],
            row["iter_delta_scalar_minus_grouped"],
            row["best_scalar_rho"],
            row["best_group_rhos"],
            elapsed,
        )
        summary_rows = summarize(rows)
        write_csv(os.path.join(args.outdir, "trial_results.csv"), rows)
        write_csv(os.path.join(args.outdir, "case_summary.csv"), summary_rows)
        with open(os.path.join(args.outdir, "trial_results.json"), "w") as f:
            json.dump(rows, f, indent=2)
        with open(os.path.join(args.outdir, "case_summary.json"), "w") as f:
            json.dump(summary_rows, f, indent=2)
        logging.info(
            "[%d/%d] WROTE partial results to %s",
            done,
            total,
            args.outdir,
        )

    summary_rows = summarize(rows)
    write_csv(os.path.join(args.outdir, "trial_results.csv"), rows)
    write_csv(os.path.join(args.outdir, "case_summary.csv"), summary_rows)
    with open(os.path.join(args.outdir, "trial_results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(args.outdir, "case_summary.json"), "w") as f:
        json.dump(summary_rows, f, indent=2)

    logging.info("")
    logging.info("Case summary:")
    for row in summary_rows:
        logging.info(
            "{case}: grouped_wins={grouped_wins}/{trials}, "
            "mean_delta={mean_iter_delta_scalar_minus_grouped:.2f}, "
            "mean_ratio={mean_iter_ratio_scalar_over_grouped:.3f}".format(**row)
        )
    logging.info("")
    logging.info("Wrote results to %s", args.outdir)


if __name__ == "__main__":
    main()
