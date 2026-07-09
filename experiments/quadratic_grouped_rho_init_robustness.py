from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from exact_grad.quadratic_admm_jax_and_np import (
    generate_vectorrho_friendly_dataset,
    online_admm,
)
from vector_admm.vector_rho_quadratic_admm_known_grouping import (
    run_online_group_rho_admm,
)

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - tqdm is optional
    tqdm = None


@dataclass(frozen=True)
class CaseSpec:
    name: str
    scales: tuple[float, float, float]
    corrs: tuple[float, float, float]
    fracs: tuple[float, float, float]
    x_scales: tuple[float, float, float] = (0.1, 1.0, 5.0)
    noise: float = 0.1


def default_cases() -> list[CaseSpec]:
    return [
        CaseSpec(
            name="mild_negative_control",
            scales=(0.5, 1.0, 2.0),
            corrs=(0.2, 0.2, 0.2),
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


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def setup_logging(outdir: str) -> str:
    os.makedirs(outdir, exist_ok=True)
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

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console_handler)
    return log_path


def safe_last(values, default=float("nan")) -> float:
    if values is None:
        return default
    arr = np.asarray(values)
    if arr.size == 0:
        return default
    return float(arr.reshape(-1)[-1])


def group_norms(vec: jnp.ndarray, group_ids: jnp.ndarray) -> list[float]:
    num_groups = int(jnp.max(group_ids)) + 1
    return [float(jnp.linalg.norm(vec[group_ids == g])) for g in range(num_groups)]


def infer_converged(iters: int, max_iters: int) -> bool:
    return int(iters) < int(max_iters)


def run_one(
    case: CaseSpec,
    trial: int,
    rho0: float,
    args: argparse.Namespace,
) -> dict[str, object]:
    key = jax.random.PRNGKey(args.seed + trial)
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
    n = A.shape[1]
    group_ids = jnp.asarray(meta["group_ids"])
    num_groups = int(jnp.max(group_ids)) + 1

    scalar_start = time.perf_counter()
    _, scalar_rho_final, scalar_logs = online_admm(
        A,
        b,
        max_it=args.max_iters,
        rho0=rho0,
        eta=args.scalar_eta,
        online=True,
        online_type=args.online_type,
        loss_type=args.loss_type,
        param="nu",
        eps_abs=args.eps_abs,
        eps_rel=args.eps_rel,
        rho_clip=(args.rho_min, args.rho_max),
        nu_clip=(jnp.log(args.rho_min), jnp.log(args.rho_max)),
    )
    scalar_elapsed = time.perf_counter() - scalar_start

    group_start = time.perf_counter()
    grouped_logs = run_online_group_rho_admm(
        A=A,
        b=b,
        x0=jnp.zeros(n),
        y0=jnp.zeros(n),
        lam0=jnp.zeros(n),
        u_group0=jnp.full((num_groups,), jnp.log(rho0)),
        group_ids=group_ids,
        max_iters=args.max_iters,
        T_rollout=args.t_rollout,
        eta=args.group_eta,
        rho_bounds=(args.rho_min, args.rho_max),
        loss_type=args.loss_type,
        eps_abs=args.eps_abs,
        eps_rel=args.eps_rel,
        clip_grad=args.clip_grad,
        online_mode=args.online_type,
        fd_h=args.fd_h,
        track_objective=True,
        online=True,
    )
    grouped_elapsed = time.perf_counter() - group_start

    scalar_iters = int(scalar_logs["iters"])
    grouped_iters = int(grouped_logs.iters)
    scalar_converged = infer_converged(scalar_iters, args.max_iters)
    grouped_converged = infer_converged(grouped_iters, args.max_iters)

    scalar_final_r = safe_last(scalar_logs["r_norm_hist"])
    scalar_final_s = safe_last(scalar_logs["s_norm_hist"])
    grouped_final_r = safe_last(grouped_logs.r_norm_hist)
    grouped_final_s = safe_last(grouped_logs.s_norm_hist)
    grouped_rho_final = np.asarray(grouped_logs.rho_hist[-1])
    grouped_rho_by_group = [
        float(np.median(grouped_rho_final[np.asarray(group_ids) == g]))
        for g in range(num_groups)
    ]

    # Scalar code currently logs only global residuals. For grouped runs, also log
    # the group spread using the final rho trajectory and global residual histories.
    winner = "grouped" if (
        (grouped_converged and not scalar_converged)
        or (grouped_converged == scalar_converged and grouped_iters < scalar_iters)
        or (
            grouped_converged == scalar_converged
            and grouped_iters == scalar_iters
            and grouped_final_r + grouped_final_s < scalar_final_r + scalar_final_s
        )
    ) else "scalar"

    return {
        "case": case.name,
        "trial": trial,
        "rho0": rho0,
        "winner": winner,
        "scalar_iters": scalar_iters,
        "grouped_iters": grouped_iters,
        "iter_delta_scalar_minus_grouped": scalar_iters - grouped_iters,
        "scalar_converged": scalar_converged,
        "grouped_converged": grouped_converged,
        "scalar_final_rho": float(scalar_rho_final),
        "grouped_final_rhos": json.dumps(grouped_rho_by_group),
        "scalar_final_r": scalar_final_r,
        "scalar_final_s": scalar_final_s,
        "grouped_final_r": grouped_final_r,
        "grouped_final_s": grouped_final_s,
        "scalar_obj": safe_last(scalar_logs["obj"]),
        "grouped_obj": safe_last(grouped_logs.obj_hist),
        "scalar_elapsed_sec": scalar_elapsed,
        "grouped_elapsed_sec": grouped_elapsed,
        "scales": json.dumps(case.scales),
        "corrs": json.dumps(case.corrs),
        "fracs": json.dumps(case.fracs),
    }


def write_csv(path: str, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary = []
    keys = sorted({(r["case"], r["rho0"]) for r in rows}, key=lambda x: (str(x[0]), float(x[1])))
    for case, rho0 in keys:
        subset = [r for r in rows if r["case"] == case and r["rho0"] == rho0]
        scalar_iters = np.asarray([float(r["scalar_iters"]) for r in subset])
        grouped_iters = np.asarray([float(r["grouped_iters"]) for r in subset])
        summary.append(
            {
                "case": case,
                "rho0": rho0,
                "trials": len(subset),
                "grouped_wins": sum(r["winner"] == "grouped" for r in subset),
                "scalar_wins": sum(r["winner"] == "scalar" for r in subset),
                "scalar_conv_rate": float(np.mean([bool(r["scalar_converged"]) for r in subset])),
                "grouped_conv_rate": float(np.mean([bool(r["grouped_converged"]) for r in subset])),
                "mean_scalar_iters": float(scalar_iters.mean()),
                "mean_grouped_iters": float(grouped_iters.mean()),
                "mean_iter_delta_scalar_minus_grouped": float((scalar_iters - grouped_iters).mean()),
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Robustness of online scalar/grouped rho to rho0 initialization."
    )
    parser.add_argument("--m", type=int, default=80)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iters", type=int, default=150)
    parser.add_argument("--eps-abs", type=float, default=1e-4)
    parser.add_argument("--eps-rel", type=float, default=1e-3)
    parser.add_argument("--rho-min", type=float, default=1e-4)
    parser.add_argument("--rho-max", type=float, default=1e4)
    parser.add_argument("--scalar-eta", type=float, default=5e-2)
    parser.add_argument("--group-eta", type=float, default=1e-2)
    parser.add_argument("--t-rollout", type=int, default=5)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--fd-h", type=float, default=0.05)
    parser.add_argument("--loss-type", choices=["bal", "sum"], default="bal")
    parser.add_argument(
        "--online-type",
        choices=["analytic", "exact_grad", "finite_diff"],
        default="analytic",
    )
    parser.add_argument(
        "--init-rhos",
        default="1e-4,1e-2,1,1e2,1e4",
        help="Comma-separated shared initial rho values.",
    )
    parser.add_argument(
        "--cases",
        default="extreme_uneven_groups",
        help="Comma-separated case names, or 'all'.",
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(
            "quadratic_rho_init_robustness",
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        ),
    )
    parser.add_argument("--no-progress", dest="progress", action="store_false")
    parser.set_defaults(progress=True)
    args = parser.parse_args()

    log_path = setup_logging(args.outdir)
    init_rhos = parse_float_list(args.init_rhos)
    cases = default_cases()
    if args.cases != "all":
        wanted = {name.strip() for name in args.cases.split(",") if name.strip()}
        cases = [case for case in cases if case.name in wanted]
        missing = wanted - {case.name for case in cases}
        if missing:
            raise ValueError(f"Unknown case name(s): {sorted(missing)}")

    config = {
        **vars(args),
        "init_rhos": init_rhos,
        "case_specs": [asdict(case) for case in cases],
    }
    with open(os.path.join(args.outdir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    logging.info("Writing outputs to %s", args.outdir)
    logging.info("Logging to %s", log_path)
    logging.info("init rhos=%s", init_rhos)

    tasks = [(case, trial, rho0) for case in cases for trial in range(args.trials) for rho0 in init_rhos]
    iterator = tasks
    if args.progress and tqdm is not None:
        iterator = tqdm(tasks, desc="case/trial/rho0")

    rows: list[dict[str, object]] = []
    total = len(tasks)
    for done, (case, trial, rho0) in enumerate(iterator, start=1):
        t0 = time.perf_counter()
        logging.info("[%d/%d] START case=%s trial=%d rho0=%g", done, total, case.name, trial, rho0)
        row = run_one(case, trial, rho0, args)
        rows.append(row)
        elapsed = time.perf_counter() - t0
        logging.info(
            "[%d/%d] DONE case=%s trial=%d rho0=%g winner=%s scalar_iters=%s grouped_iters=%s "
            "scalar_conv=%s grouped_conv=%s elapsed=%.2fs",
            done,
            total,
            case.name,
            trial,
            rho0,
            row["winner"],
            row["scalar_iters"],
            row["grouped_iters"],
            row["scalar_converged"],
            row["grouped_converged"],
            elapsed,
        )

        summary_rows = summarize(rows)
        write_csv(os.path.join(args.outdir, "trial_results.csv"), rows)
        write_csv(os.path.join(args.outdir, "summary_by_rho0.csv"), summary_rows)
        with open(os.path.join(args.outdir, "trial_results.json"), "w") as f:
            json.dump(rows, f, indent=2)
        with open(os.path.join(args.outdir, "summary_by_rho0.json"), "w") as f:
            json.dump(summary_rows, f, indent=2)

    logging.info("Done. Wrote results to %s", args.outdir)


if __name__ == "__main__":
    main()
