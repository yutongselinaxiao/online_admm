# main.py
from __future__ import annotations
from typing import Dict, List, Tuple
import os
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import trange

# Backends & driver
from backends.l2_ball import L2BallBackend
from backends.svm import SVMBackend
from online_driver import online_admm

# Plot helpers (DO NOT reimplement — we import and call them)
from plot_helper_exact_grad import (
    ensure_dir,
    method_key,
    aggregate_final_metrics,
    plot_cv_obj_twin_per_method,
    plot_iters_boxplot,
    plot_rho_trajectories_all,
    plot_rho_trajectories_per_method,
)

# --------------------------
# Config
# --------------------------

ROOT_DIR = "exact_gradient_results_experiment"
PLOTS_DIR = os.path.join(ROOT_DIR, "aggregate_plots")

# Methods: (loss_type, online, online_type, param)
# Keep balanced set; you can add/remove entries freely.
METHODS: List[Tuple[str, bool, str, str]] = [
    ("bal", True,  "exact_grad", "nu"),
    ("sum", True,  "exact_grad", "nu"),
    ("lyap", True, "exact_grad", "nu"),   # only valid for L2-ball backend
    ("bal", True,  "finite_diff", "nu"),
    ("sum", True,  "finite_diff", "nu"),
    ("bal", False, "exact_grad", "rho"),  # offline reference
    ("lyap", True, "finite_diff", "nu"),
]

NUM_TRIALS = 5

# Shared solver settings
MAX_IT = 1000
RHO0 = 1.0
ETA = 5e-2
RHO_CLIP = (1e-6, 1e6)
NU_CLIP = (-30.0, 30.0)
GCLIP = 1e3
EPS_ABS, EPS_REL = 1e-4, 1e-3


# --------------------------
# Data generators
# --------------------------

def gen_l2_data(key: jax.Array, m: int, n: int, noise: float = 0.05):
    kA, kx, kn = jax.random.split(key, 3)
    A = jax.random.normal(kA, (m, n)) / jnp.sqrt(m)
    x_true = jax.random.normal(kx, (n,))
    x_true = x_true / jnp.linalg.norm(x_true)
    b = A @ x_true + noise * jax.random.normal(kn, (m,))
    return A, b


def gen_svm_data(key: jax.Array, n: int, d: int, sep_noise: float = 0.1):
    kX, kw, kε = jax.random.split(key, 3)
    X = jax.random.normal(kX, (n, d))
    w0 = jax.random.normal(kw, (d,))
    b0 = 0.1
    margins = X @ w0 + b0 + sep_noise * jax.random.normal(kε, (n,))
    y = jnp.sign(margins)
    y = jnp.where(y == 0, 1.0, y)  # guard against zeros
    return X, y


# --------------------------
# Experiment runner per problem
# --------------------------

def run_suite_for_problem(
    problem_name: str,
    backend_factory,
    data_gen,
    methods: List[Tuple[str, bool, str, str]],
    num_trials: int,
    *,
    # SVM-specific kwargs passthrough (e.g., C=1.0); ignored by L2
    backend_kwargs: dict | None = None,
    # L2 data dims or SVM data dims
    dims: dict = None,
):
    """
    Runs all methods for a given problem on multiple trials.
    Aggregates logs and plots using the shared plot helpers.
    Results for each problem go into their own subfolder under aggregate_plots.
    """
    ensure_dir(ROOT_DIR)
    ensure_dir(PLOTS_DIR)

    # Per-problem containers
    rho_hist: Dict[Tuple[str, bool, str, str],
                   List[np.ndarray]] = {m: [] for m in methods}
    cv_hist:  Dict[Tuple[str, bool, str, str], List[np.ndarray]] = {
        m: [] for m in methods}  # constraint violation
    obj_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]] = {
        m: [] for m in methods}  # f(x)+g(z)
    iters_taken: Dict[Tuple[str, bool, str, str],
                      List[int]] = {m: [] for m in methods}

    problem_dir = os.path.join(PLOTS_DIR, f"{problem_name}")
    ensure_dir(problem_dir)

    # Trials
    base = jax.random.key(0)
    trial_keys = jax.random.split(base, num_trials)
    # for t in trange(num_trials, desc=f"Running {problem_name.upper()} trials"):
    for t in range(num_trials):
        sub = trial_keys[t]
        # Generate data
        if problem_name == "l2":
            m, n = dims.get("m", 80), dims.get("n", 50)
            A, b = gen_l2_data(sub, m, n, noise=dims.get("noise", 0.05))
            backend = backend_factory(A, b)
        elif problem_name == "svm":
            n, d = dims.get("n", 200), dims.get("d", 30)
            X, y = gen_svm_data(
                sub, n, d, sep_noise=dims.get("sep_noise", 0.1))
            backend = backend_factory(X, y, **(backend_kwargs or {}))
        else:
            raise ValueError("Unknown problem name")

        # Per-trial text summary
        trial_summary = os.path.join(
            problem_dir, f"summary_{problem_name}_trial_{t}.txt")
        with open(trial_summary, "w") as f:
            for (loss_type, online, online_type, param) in methods:
                # Disallow lyap for SVM
                print(
                    f"Running method: {loss_type}, {online}, {online_type}, {param}")
                if problem_name == "svm" and loss_type == "lyap":
                    continue

                # Run solver
                state, rho_final, logs = online_admm(
                    backend=backend,
                    max_it=MAX_IT, rho0=RHO0, eta=ETA,
                    online=online, online_type=online_type,
                    loss_type=loss_type, param=param,
                    rho_clip=RHO_CLIP, gclip=GCLIP, nu_clip=NU_CLIP,
                    eps_abs=EPS_ABS, eps_rel=EPS_REL,
                )

                # Log summary
                f.write(
                    f"=== {problem_name} | {loss_type} | online={online} | type={online_type} | param={param} ===\n")
                f.write(f"final obj_fg: {float(logs['obj_fg'][-1])}\n")
                f.write(f"final rho:    {float(rho_final)}\n")
                f.write(f"iters:        {int(logs['iters'])}\n")
                f.write(
                    f"last ||r||, ||s||: {float(logs['r_norm_hist'][-1])}, {float(logs['s_norm_hist'][-1])}\n\n")

                # Accumulate histories
                mk = method_key(loss_type, online, online_type, param)
                rho_hist[mk].append(np.asarray(logs["rho_hist"]))
                cv_hist[mk].append(np.asarray(logs["r_norm_hist"]))
                obj_hist[mk].append(np.asarray(logs["obj_fg"]))
                iters_taken[mk].append(int(logs["iters"]))

    # === After all trials, make plots just like in your pipeline ===

    # 1) Per-method twin-axis: constraint violation & objective vs iteration
    plot_cv_obj_twin_per_method(
        cv_hist, obj_hist,
        outdir=os.path.join(problem_dir, "cv_obj_twin"),
        ylog_cv=True, ylog_obj=False,
        show_mean_band=True, alpha_runs=0.25
    )

    # 2) Boxplot of iterations to finish
    ordered_methods = sorted(
        iters_taken.keys(), key=lambda k: (k[0], k[2], k[3], k[1]))
    plot_iters_boxplot(
        iters_taken,
        outpath=os.path.join(problem_dir, "boxplot_iterations.png"),
        order_keys=ordered_methods
    )

    # 3) ρ trajectories: overlay (all methods) + per-method
    plot_rho_trajectories_all(
        rho_hist,
        title=rf"ρ Trajectories Across Methods — {problem_name} (mean ± std shaded)",
        outpath=os.path.join(problem_dir, "rho_trajectories_all.png"),
        y_log=True, show_mean_band=True, alpha_runs=0.25
    )
    plot_rho_trajectories_per_method(
        rho_hist,
        outdir=os.path.join(problem_dir, "rho_trajectories_by_method"),
        y_log=True
    )

    # Also return raw structures in case you want to chain programmatically
    return {
        "rho_hist": rho_hist,
        "constraint_violation": cv_hist,
        "objective_hist_fg": obj_hist,
        "iters_taken": iters_taken,
    }


# --------------------------
# Entry point
# --------------------------

if __name__ == "__main__":
    ensure_dir(ROOT_DIR)
    ensure_dir(PLOTS_DIR)

    # ---- L2-ball suite ----
    print("Running L2-ball suite...")
    l2_results = run_suite_for_problem(
        problem_name="l2",
        backend_factory=lambda A, b: L2BallBackend(A, b),
        data_gen=gen_l2_data,
        methods=METHODS,
        num_trials=NUM_TRIALS,
        dims={"m": 80, "n": 50, "noise": 0.05},
    )

    # ---- SVM suite ----
    # Note: lyap is automatically skipped for SVM in run_suite_for_problem
    # print("Running SVM suite...")
    # svm_results = run_suite_for_problem(
    #     problem_name="svm",
    #     backend_factory=lambda X, y, C=1.0: SVMBackend(X, y, C=C),
    #     data_gen=gen_svm_data,
    #     methods=METHODS,
    #     num_trials=1,
    #     dims={"n": 200, "d": 30, "sep_noise": 0.1},
    #     backend_kwargs={"C": 1.0},
    # )

    print(f"Plots written under: {PLOTS_DIR}")
