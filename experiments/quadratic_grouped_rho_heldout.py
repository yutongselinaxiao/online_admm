from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from exact_grad.quadratic_admm_jax_and_np import generate_vectorrho_friendly_dataset
from experiments.quadratic_grouped_rho_oracle import (
    ADMMState,
    CaseSpec,
    admm_step_with_metrics_compiled,
    default_cases,
    expand_group_rhos,
    run_fixed_metric_admm,
    solve_ball_constrained_least_squares,
)


SCALAR_CANDIDATES = [
    1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1,
    1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4,
]

# Seventeen configurations give both methods the same number of training
# evaluations. Five diagonal fallbacks cover the full scale range; twelve
# nonuniform tuples are fixed before any train/test data are generated.
GROUPED_CANDIDATES = [
    (1e-4, 1e-4, 1e-4),
    (1e-2, 1e-2, 1e-2),
    (1.0, 1.0, 1.0),
    (1e2, 1e2, 1e2),
    (1e4, 1e4, 1e4),
    (1e-4, 1e-2, 1.0),
    (1e-2, 1.0, 1e2),
    (1.0, 1e2, 1e4),
    (1e-4, 1.0, 1e4),
    (1e-4, 1e2, 1e4),
    (1e-2, 1.0, 1e4),
    (1e-4, 1.0, 1e2),
    (1e4, 1e2, 1.0),
    (1e2, 1.0, 1e-2),
    (1.0, 1e-2, 1e-4),
    (1e4, 1.0, 1e-4),
    (1e2, 1.0, 1e-4),
]


def setup_logging(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger()
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler = logging.FileHandler(outdir / "run.log", mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console_handler)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_problem(case: CaseSpec, seed: int, args: argparse.Namespace):
    key = jax.random.PRNGKey(seed)
    A, b, _, meta = generate_vectorrho_friendly_dataset(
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
    group_ids = jnp.asarray(meta["group_ids"])
    _, reference_obj = solve_ball_constrained_least_squares(A, b)
    return A, b, group_ids, reference_obj


def run_fixed(A, b, group_ids, reference_obj, rhos, args):
    if np.isscalar(rhos):
        rho_by_coord = jnp.full((A.shape[1],), float(rhos), dtype=jnp.float64)
    else:
        rho_by_coord = expand_group_rhos(rhos, group_ids)
    return run_fixed_metric_admm(
        A,
        b,
        rho_by_coord,
        group_ids,
        max_iters=args.max_iters,
        tol_stat=1e-4,
        tol_feas=1e-6,
        step_size=1e-2,
        reference_obj=reference_obj,
        tol_obj_gap=args.tol_obj_gap,
    )


def tune_method(
    case: CaseSpec,
    method: str,
    candidates,
    train_seeds: list[int],
    args: argparse.Namespace,
) -> tuple[object, list[dict[str, object]]]:
    problems = [make_problem(case, seed, args) for seed in train_seeds]
    rows = []
    for candidate_index, candidate in enumerate(candidates):
        started = time.perf_counter()
        results = [run_fixed(*problem, candidate, args) for problem in problems]
        elapsed = time.perf_counter() - started
        failures = sum(not result.converged for result in results)
        mean_iters = float(np.mean([result.iters for result in results]))
        mean_gap = float(np.mean([result.final_rel_obj_gap for result in results]))
        rows.append(
            {
                "case": case.name,
                "method": method,
                "candidate_index": candidate_index,
                "candidate": json.dumps(candidate),
                "train_instances": len(train_seeds),
                "failures": failures,
                "mean_iters": mean_iters,
                "mean_final_gap": mean_gap,
                "tuning_elapsed_sec": elapsed,
            }
        )
    best_row = min(
        rows,
        key=lambda row: (
            int(row["failures"]),
            float(row["mean_iters"]),
            float(row["mean_final_gap"]),
        ),
    )
    return candidates[int(best_row["candidate_index"])], rows


def run_adaptive(A, b, group_ids, reference_obj, method: str, args):
    n = A.shape[1]
    state = ADMMState(jnp.zeros(n), jnp.zeros(n), jnp.zeros(n))
    group_ids_np = np.asarray(group_ids)
    num_groups = int(group_ids_np.max()) + 1
    group_indices = [np.flatnonzero(group_ids_np == group) for group in range(num_groups)]
    u_min, u_max = math.log(args.rho_min), math.log(args.rho_max)
    if method == "online_scalar":
        u_value = math.log(args.rho0)
    else:
        u_groups = np.full(num_groups, math.log(args.rho0), dtype=float)
    final_gap = math.inf
    final_rhos = None
    started = time.perf_counter()

    for iteration in range(1, args.max_iters + 1):
        if method == "online_scalar":
            rho_by_coord = jnp.full((n,), math.exp(u_value), dtype=jnp.float64)
        else:
            rho_by_coord = jnp.asarray(np.exp(u_groups)[group_ids_np], dtype=jnp.float64)
        u_by_coord = jnp.log(rho_by_coord)
        state, logs, current_obj_device, _ = admm_step_with_metrics_compiled(
            A, b, state, u_by_coord
        )
        r_np, s_np, current_obj = jax.device_get(
            (logs["r"], logs["s"], current_obj_device)
        )
        final_gap = abs(float(current_obj) - reference_obj) / max(1.0, abs(reference_obj))
        final_rhos = np.asarray(rho_by_coord)
        if final_gap <= args.tol_obj_gap:
            converged = True
            break

        if method == "online_scalar":
            r_norm = max(float(np.linalg.norm(r_np)), 1e-12)
            s_norm = max(float(np.linalg.norm(s_np)), 1e-12)
            gradient = np.clip(2.0 * (math.log(s_norm) - math.log(r_norm)), -2.0, 2.0)
            u_value = float(np.clip(u_value - args.online_eta * gradient, u_min, u_max))
        elif method == "mpsra":
            # MpSRA (Lozenski, McCann & Wohlberg, IEEE OJSP 2026; arXiv:2502.21202):
            #   rho_j <- ||y_j^(k+1) - y_j^(k)|| / ||B_j(z_j^(k+1) - z_j^(k))||
            # applied every T iterations (the paper heuristically selects T=5).
            # Mapping: the dual update gives ||d y_j|| = rho_j * ||r_j||, and the dual
            # residual s_j = rho_j * ||B_j d z_j|| gives ||B_j d z_j|| = s_j / rho_j.
            # Hence rho_j_new = rho_j^2 * ||r_j|| / ||s_j||. Curvature-free; degenerate
            # cases use the paper's multiplicative safeguards (tau = 10). No convergence
            # guarantee is claimed for the adapted sequence.
            if iteration % 5 == 0:
                for group, indices in enumerate(group_indices):
                    r_norm = max(float(np.linalg.norm(r_np[indices])), 1e-12)
                    s_norm = max(float(np.linalg.norm(s_np[indices])), 1e-12)
                    rho_g = math.exp(float(u_groups[group]))
                    dual_step = rho_g * r_norm              # ||d y_j||
                    z_step = s_norm / max(rho_g, 1e-12)     # ||B_j d z_j||
                    if dual_step <= 1e-12 and z_step <= 1e-12:
                        continue
                    if dual_step <= 1e-12:
                        rho_new = rho_g / 10.0
                    elif z_step <= 1e-12:
                        rho_new = rho_g * 10.0
                    else:
                        rho_new = dual_step / z_step
                    u_groups[group] = float(
                        np.clip(math.log(max(rho_new, 1e-300)), u_min, u_max)
                    )
        else:
            for group, indices in enumerate(group_indices):
                r_norm = max(float(np.linalg.norm(r_np[indices])), 1e-12)
                s_norm = max(float(np.linalg.norm(s_np[indices])), 1e-12)
                gradient = np.clip(
                    2.0 * (math.log(s_norm) - math.log(r_norm)), -2.0, 2.0
                )
                u_groups[group] = np.clip(
                    u_groups[group] - args.online_eta * gradient, u_min, u_max
                )
    else:
        converged = False
        iteration = args.max_iters

    elapsed = time.perf_counter() - started
    if method == "online_scalar":
        selected_rhos = [float(final_rhos[0])]
    else:
        selected_rhos = [
            float(np.median(final_rhos[group_ids_np == group]))
            for group in range(num_groups)
        ]
    return {
        "iters": iteration,
        "converged": converged,
        "final_rel_obj_gap": final_gap,
        "elapsed_sec": elapsed,
        "final_rhos": selected_rhos,
    }


def evaluate_case(
    case: CaseSpec,
    selected_scalar: float,
    selected_grouped: tuple[float, ...],
    test_seeds: list[int],
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    rows = []
    for seed in test_seeds:
        A, b, group_ids, reference_obj = make_problem(case, seed, args)
        for method, config in [
            ("fixed_scalar", selected_scalar),
            ("fixed_grouped", selected_grouped),
        ]:
            started = time.perf_counter()
            result = run_fixed(A, b, group_ids, reference_obj, config, args)
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "case": case.name,
                    "seed": seed,
                    "method": method,
                    "configuration": json.dumps(config),
                    "iters": result.iters,
                    "converged": result.converged,
                    "final_rel_obj_gap": result.final_rel_obj_gap,
                    "elapsed_sec": elapsed,
                }
            )
        for method in ["online_scalar", "online_grouped", "mpsra"]:
            result = run_adaptive(A, b, group_ids, reference_obj, method, args)
            rows.append(
                {
                    "case": case.name,
                    "seed": seed,
                    "method": method,
                    "configuration": json.dumps({"rho0": args.rho0, "eta": args.online_eta}),
                    "iters": result["iters"],
                    "converged": result["converged"],
                    "final_rel_obj_gap": result["final_rel_obj_gap"],
                    "elapsed_sec": result["elapsed_sec"],
                }
            )
    return rows


def summarize_test(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary = []
    keys = sorted({(str(row["case"]), str(row["method"])) for row in rows})
    for case, method in keys:
        subset = [row for row in rows if row["case"] == case and row["method"] == method]
        summary.append(
            {
                "case": case,
                "method": method,
                "test_instances": len(subset),
                "converged": sum(bool(row["converged"]) for row in subset),
                "convergence_rate": float(np.mean([bool(row["converged"]) for row in subset])),
                "mean_iters": float(np.mean([float(row["iters"]) for row in subset])),
                "median_iters": float(np.median([float(row["iters"]) for row in subset])),
                "mean_elapsed_sec": float(np.mean([float(row["elapsed_sec"]) for row in subset])),
                "median_elapsed_sec": float(np.median([float(row["elapsed_sec"]) for row in subset])),
                "median_final_gap": float(
                    np.median([float(row["final_rel_obj_gap"]) for row in subset])
                ),
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Held-out scalar/grouped rho comparison with equal tuning evaluations."
    )
    parser.add_argument("--m", type=int, default=80)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--train-seeds", default="0:10")
    parser.add_argument("--test-seeds", default="100:120")
    parser.add_argument("--max-iters", type=int, default=300)
    parser.add_argument("--tol-obj-gap", type=float, default=1e-6)
    parser.add_argument("--rho0", type=float, default=1.0)
    parser.add_argument("--online-eta", type=float, default=0.05)
    parser.add_argument("--rho-min", type=float, default=1e-4)
    parser.add_argument("--rho-max", type=float, default=1e4)
    parser.add_argument(
        "--cases",
        default="homogeneous_control,moderate_group_heterogeneity,extreme_uneven_groups",
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(
            "quadratic_rho_heldout", datetime.now().strftime("%Y%m%d_%H%M%S")
        ),
    )
    args = parser.parse_args()

    def parse_seed_range(text: str) -> list[int]:
        start, stop = (int(value) for value in text.split(":"))
        return list(range(start, stop))

    train_seeds = parse_seed_range(args.train_seeds)
    test_seeds = parse_seed_range(args.test_seeds)
    if set(train_seeds) & set(test_seeds):
        raise ValueError("Training and test seeds must be disjoint.")
    if len(SCALAR_CANDIDATES) != len(GROUPED_CANDIDATES):
        raise AssertionError("Scalar and grouped methods must have equal candidate counts.")

    cases_by_name = {case.name: case for case in default_cases()}
    requested = [name.strip() for name in args.cases.split(",") if name.strip()]
    cases = [cases_by_name[name] for name in requested]
    outdir = Path(args.outdir)
    setup_logging(outdir)
    config = {
        **vars(args),
        "train_seeds": train_seeds,
        "test_seeds": test_seeds,
        "scalar_candidates": SCALAR_CANDIDATES,
        "grouped_candidates": GROUPED_CANDIDATES,
        "case_specs": [asdict(case) for case in cases],
    }
    with (outdir / "config.json").open("w") as handle:
        json.dump(config, handle, indent=2)

    tuning_rows = []
    test_rows = []
    selected = {}
    for case_index, case in enumerate(cases, start=1):
        logging.info("[%d/%d] tuning case=%s", case_index, len(cases), case.name)
        scalar, scalar_rows = tune_method(
            case, "fixed_scalar", SCALAR_CANDIDATES, train_seeds, args
        )
        grouped, grouped_rows = tune_method(
            case, "fixed_grouped", GROUPED_CANDIDATES, train_seeds, args
        )
        tuning_rows.extend(scalar_rows + grouped_rows)
        selected[case.name] = {"fixed_scalar": scalar, "fixed_grouped": grouped}
        write_csv(outdir / "tuning_results.csv", tuning_rows)
        with (outdir / "selected_configurations.json").open("w") as handle:
            json.dump(selected, handle, indent=2)
        logging.info("selected case=%s scalar=%s grouped=%s", case.name, scalar, grouped)

        case_rows = evaluate_case(case, scalar, grouped, test_seeds, args)
        test_rows.extend(case_rows)
        write_csv(outdir / "test_results.csv", test_rows)
        write_csv(outdir / "test_summary.csv", summarize_test(test_rows))
        logging.info("completed held-out case=%s rows=%d", case.name, len(case_rows))

    logging.info("Done. Wrote held-out results to %s", outdir)


if __name__ == "__main__":
    main()
