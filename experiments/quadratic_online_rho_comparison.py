from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from experiments.quadratic_grouped_rho_heldout import (
    default_cases,
    make_problem,
    run_adaptive,
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for method in ["online_scalar", "online_grouped"]:
        subset = [row for row in rows if row["method"] == method]
        output.append(
            {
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
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Online scalar vs grouped rho only; no grid search.")
    parser.add_argument("--m", type=int, default=80)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--test-seeds", default="100:120")
    parser.add_argument("--case", default="extreme_uneven_groups")
    parser.add_argument("--max-iters", type=int, default=500)
    parser.add_argument("--tol-obj-gap", type=float, default=1e-6)
    parser.add_argument("--rho0", type=float, default=1.0)
    parser.add_argument("--online-eta", type=float, default=0.05)
    parser.add_argument("--rho-min", type=float, default=1e-4)
    parser.add_argument("--rho-max", type=float, default=1e4)
    parser.add_argument(
        "--outdir", default="quadratic_rho_online/20260621_extreme_online_500"
    )
    args = parser.parse_args()

    start, stop = (int(value) for value in args.test_seeds.split(":"))
    seeds = list(range(start, stop))
    cases = {case.name: case for case in default_cases()}
    case = cases[args.case]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[logging.FileHandler(outdir / "run.log", mode="w"), logging.StreamHandler()],
    )
    with (outdir / "config.json").open("w") as handle:
        json.dump({**vars(args), "seeds": seeds, "case_spec": asdict(case)}, handle, indent=2)

    rows: list[dict[str, object]] = []
    for index, seed in enumerate(seeds, start=1):
        A, b, group_ids, reference_obj = make_problem(case, seed, args)
        for method in ["online_scalar", "online_grouped"]:
            result = run_adaptive(A, b, group_ids, reference_obj, method, args)
            row = {
                "case": case.name,
                "seed": seed,
                "method": method,
                "rho0": args.rho0,
                "eta": args.online_eta,
                "iters": result["iters"],
                "converged": result["converged"],
                "final_rel_obj_gap": result["final_rel_obj_gap"],
                "elapsed_sec": result["elapsed_sec"],
                "final_rhos": json.dumps(result["final_rhos"]),
            }
            rows.append(row)
            logging.info(
                "[%d/%d] seed=%d method=%s iters=%d converged=%s gap=%.3e rhos=%s",
                index,
                len(seeds),
                seed,
                method,
                row["iters"],
                row["converged"],
                row["final_rel_obj_gap"],
                row["final_rhos"],
            )
        write_csv(outdir / "results.csv", rows)
        write_csv(outdir / "summary.csv", summarize(rows))


if __name__ == "__main__":
    main()
