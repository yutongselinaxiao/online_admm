# compare the jax version of admm with exact gradients to the numpy version

from typing import Dict, List, Tuple
import os
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import trange
# Backends & driver
from exact_grad.online_driver import online_admm
# from exact_grad.simple_admm_exact_gradient import *
from exact_grad.quadratic_admm_jax_and_np import *
# Plot helpers (DO NOT reimplement — we import and call them)
from exact_grad.plot_helper_exact_grad import (
    ensure_dir,
    method_key,
    aggregate_final_metrics,
    plot_cv_obj_twin_per_method,
    plot_iters_boxplot,
    plot_rho_trajectories_all,
    plot_rho_trajectories_per_method,
)
from admm_svm.admm_svm import *
from online_simple_admm import *

key = jax.random.key(0)
m, n = 200, 50
root_dir = "admm_comparison_between_vector_and_scalar_rho"
os.makedirs(root_dir, exist_ok=True)

methods = [
    # ("bal", True, "exact_grad", "rho"),
    ("bal", True, "exact_grad", "nu"),
    # ("sum", True, "exact_grad", "rho"),
    ("sum", True, "exact_grad", "nu"),
    # ("lyap", True, "exact_grad", "rho"),
    # ("lyap", True, "exact_grad", "nu"),
    # ("bal", True, "finite_diff", "rho"),
    ("bal", True, "finite_diff", "nu"),
    # ("sum", True, "finite_diff", "rho"),
    ("sum", True, "finite_diff", "nu"),
    # ("lyap", True, "finite_diff", "rho"),
    # ("lyap", True, "finite_diff", "nu"),
    ("bal", False, "exact_grad", "rho")
]

num_trials = 5
# rho_hist = {m: [] for m in methods}
# constraint_violation = {m: [] for m in methods}
# obj = {m: [] for m in methods}
# iters_taken = {m: [] for m in methods}
# objective_hist_fg = {m: [] for m in methods}


# Uncomment here if running comparison for jax and numpy -------------------------------------
backends = [
    "normal",
    "skewed",
    # "numpy",
    # "numpy_skewed"
]

backend_scale = {
    # "normal": 1.0,
    # "skewed_10": 10.0,
    # "skewed": 100.0,
    # "skewed_1000": 1000.0
    # "numpy": (1.0, 1.0, 1.0),
    # "numpy_skewed": (0.05, 1.0, 20.0)
    "normal": (1.0, 1.0, 1.0),
    "skewed": (0.05, 1.0, 20.0)
}

rho_hist = {}
constraint_violation = {}
obj = {}
iters_taken = {}
objective_hist_fg = {}
epi_pri_hist = {}
epi_dua_hist = {}
s_norm_hist = {}

for method in methods:
    loss_type = method[0]
    for b in backends:
        key = (method, b)
        rho_hist[key] = []
        constraint_violation[key] = []
        obj[key] = []
        iters_taken[key] = []
        objective_hist_fg[key] = []
        epi_pri_hist[key] = []
        epi_dua_hist[key] = []
        s_norm_hist[key] = []
# Uncomment above if running comparison for jax and numpy -------------------------------------


def update_dict_list(
    key: Tuple,
    logs: Dict,
):
    """
    Append new_list to the list at all the dictionaries for recording the histories
    """
    rho_hist[key].append(
        logs["rho_hist"] if "rho_hist" in logs else logs["rho"])
    constraint_violation[key].append(
        logs["r_norm_hist"] if "r_norm_hist" in logs else logs["r"])
    obj[key].append(logs["obj"])
    iters_taken[key].append(int(logs["iters"]))
    objective_hist_fg[key].append(
        logs["obj_fg"] if "obj_fg" in logs else logs["obj"])
    epi_pri_hist[key].append(logs["eps_pri_hist"])
    epi_dua_hist[key].append(logs["eps_dua_hist"])
    s_norm_hist[key].append(
        logs["s_norm_hist"] if "s_norm_hist" in logs else logs["s"])


def run_jax_admm_on_data(
    A: jnp.ndarray,
    b: jnp.ndarray,
    loss_type: str,
    online: bool,
    online_type: str,
    param: str,
    f: any,
    backend: str,
):
    print(
        f"\n=== Running online ADMM with loss_type={loss_type}, online={online}, online_type={online_type}, param={param}, backend={backend} ===")
    state, rho_final, logs = online_admm(
        A, b, max_it=1000, rho0=1.0, eta=5e-2,
        loss_type=loss_type, param=param, online=online, online_type=online_type, eps_abs=1e-4, eps_rel=1e-3
    )
    f.write(
        f"=== Summary for loss_type={loss_type}, online={online}, online_type={online_type}, param={param} ===\n")
    f.write(f"final obj: {float(logs['obj'][-1])}\n")
    f.write(f"final rho: {float(rho_final)}\n")
    f.write(f"iters: {logs['iters']}\n")
    f.write(
        f"last ||r||, ||s||: {float(logs['r_norm_hist'][-1])}, {float(logs['s_norm_hist'][-1])}\n\n")

    method = (loss_type, online, online_type, param)
    key = (method, backend)
    update_dict_list(key, logs)


def run_numpy_admm_on_data(
    A: np.ndarray,
    b: np.ndarray,
    loss_type: str,
    online: bool,
    online_type: str,
    param: str,
    f: any,
    backend: str,
):
    if loss_type != "lyap":  # skip lyap for numpy
        x0 = np.zeros(n)
        y0 = np.zeros(n)
        lam0 = np.zeros(n)
        print(
            f"\n=== Running numpy ADMM with loss_type={loss_type}, online={online}, online_type={online_type}, param={param}, backend={backend} ===")
        res = run_admm(A, b, max_iter=1000, rho0=1.0,
                       loss_type='balance' if loss_type == 'bal' else 'sum', online=online, online_mode=online_type if online_type == "finite_diff" else 'analytic', abs_tol=1e-4, rel_tol=1e-3,
                       x0=x0, y0=y0, lam0=lam0)
        method = (loss_type, online, online_type, param)
        key = (method, backend)
        update_dict_list(key, res)


# spec for different experimental settings
run_spec = "jax_200_50_new_data_gen_11_1_5trials"


for trial in range(num_trials):
    seed = trial
    key = jax.random.key(seed)
    key, subkey = jax.random.split(key)

    print(f"\n=== Trial {trial+1}/{num_trials} ===")
    summary_dir = f"{root_dir}/summaries_{run_spec}/"
    ensure_dir(summary_dir)
    summary_path = f"{root_dir}/summaries_{run_spec}/summary_{trial}.txt"
    with open(summary_path, "w") as f:
        for loss_type, online, online_type, param in methods:
            for backend in backends:
                A, b, x_true, meta = generate_vectorrho_friendly_dataset(
                    subkey, m, n, noise_level=0.05, scales=backend_scale[backend])
                run_jax_admm_on_data(
                    jnp.array(A), jnp.array(b), loss_type, online, online_type, param, f, backend)
                # run_numpy_admm_on_data(
                #     np.array(A), np.array(b), loss_type, online, online_type, param, f, backend)

    print(
        f"\nSummary of all runs in trial {trial} saved to {summary_path}")
    print(
        f"All plots saved to {root_dir}/loss_<type>_param_<type>/ directories.")

# === AFTER all trials have completed ===
# Boxplots of FINAL values across trials
finals_c, finals_o = aggregate_final_metrics(constraint_violation, obj)

# Uncomment here if running comparison for jax and numpy -------------------------------------
# Optional: choose an ordering of methods (e.g., group by loss, param)
ordered_methods = sorted(finals_c.keys(), key=lambda k: (
    k[0][0], k[0][2], k[0][3], k[0][1], k[1]))  # (loss, online_type, param, online)
# Uncomment above if running comparison for jax and numpy -------------------------------------

# ordered_methods = sorted(finals_c.keys(), key=lambda k: (
#     k[0], k[2], k[3], k[1]))  # (loss, online_type, param, online)

plots_dir = os.path.join(root_dir, f"aggregate_plots_{run_spec}")
ensure_dir(plots_dir)

# Uncomment here if running comparison for jax and numpy -------------------------------------
saved_paths = plot_objective_by_method(
    obj=obj,
    outdir=f"exact_gradient_results/{run_spec}/obj_plots",
    backends=backends,
    show_trials=True,
    show_mean=True,
    with_std=True,
    y_log=False
)
print("\nSaved:", *saved_paths, sep="\n  ")

saved_resid = plot_residuals_and_tolerances_by_method(
    r_dict=constraint_violation,
    s_dict=s_norm_hist,           # or None if you don’t have it
    eps_pri_dict=epi_pri_hist,     # or None
    eps_dua_dict=epi_dua_hist,     # or None
    outdir=f"exact_gradient_results/{run_spec}/residuals_with_tolerances",
    backends=backends,
    require_all_backends=False,    # plot even if only one backend is present
    y_log=True
)
print("\nSaved:", *saved_resid, sep="\n  ")
# Uncomment above if running comparison for jax and numpy -------------------------------------

plot_cv_obj_twin_per_method(
    constraint_violation,
    objective_hist_fg,                         # f(x)+g(z)
    outdir=os.path.join(plots_dir, "cv_obj_twin"),
    ylog_cv=True,
    ylog_obj=False,       # flip to True if you want objective on log-scale too
    show_mean_band=True,
    alpha_runs=0.25,
    num_trials=num_trials
)


plot_iters_boxplot(
    iters_taken,
    outpath=os.path.join(
        plots_dir, "boxplot_iterations.png"),
    order_keys=ordered_methods
)
# ρ trajectories: single grand figure with all methods (overlay),
# plus one figure per method with all runs + mean±std
plot_rho_trajectories_all(
    rho_hist,
    title=r"ρ Trajectories Across Methods (mean ± std shaded)",
    outpath=os.path.join(
        plots_dir, "rho_trajectories_all.png"),
    y_log=True,
    show_mean_band=True,
    alpha_runs=0.25
)

plot_rho_trajectories_per_method(
    rho_hist,
    outdir=os.path.join(plots_dir, "rho_trajectories_by_method"),
    y_log=True
)
