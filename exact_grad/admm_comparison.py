# compare the jax version of admm with exact gradients to the numpy version

from typing import Dict, List, Tuple
import os
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import trange
# Backends & driver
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

jax.config.update("jax_enable_x64", True)

key = jax.random.key(0)
m, n = 80, 50
num_trials = 20
root_dir = "admm_comparison_between_jax_and_numpy/swapped_first_two_update_steps"
os.makedirs(root_dir, exist_ok=True)
rho0 = 1
# spec for different experimental settings
run_spec = f"all_methods_20_trials_original_order_rho0_{rho0}"
exp_root_dir = os.path.join(root_dir, f"{run_spec}/")
os.makedirs(exp_root_dir, exist_ok=True)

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
    ("bal", False, "exact_grad", "rho"),
    ("bal", True, "analytic", "nu"),
    ("sum", True, "analytic", "nu"),
    # ("bal", True, "finite_diff", "nu"),
    # ("sum", True, "finite_diff", "nu"),
    # ("bal", False, "analytic", "rho")
]


# rho_hist = {m: [] for m in methods}
# constraint_violation = {m: [] for m in methods}
# obj = {m: [] for m in methods}
# iters_taken = {m: [] for m in methods}
# objective_hist_fg = {m: [] for m in methods}
# online_loss_hist = {m: [] for m in methods}


# Uncomment here if running comparison for jax and numpy -------------------------------------
backends = ["jax"]

rho_hist = {}
constraint_violation = {}
obj = {}
iters_taken = {}
objective_hist_fg = {}
epi_pri_hist = {}
epi_dua_hist = {}
s_norm_hist = {}
online_loss_hist = {}

for method in methods:
    loss_type = method[0]
    # only jax for lyap, both for others
    active_backends = ["jax"] if loss_type == "lyap" else backends
    for b in active_backends:
        key = (method, b)
        rho_hist[key] = []
        constraint_violation[key] = []
        obj[key] = []
        iters_taken[key] = []
        objective_hist_fg[key] = []
        epi_pri_hist[key] = []
        epi_dua_hist[key] = []
        s_norm_hist[key] = []
        online_loss_hist[key] = []
# Uncomment above if running comparison for jax and numpy -------------------------------------


for trial in range(num_trials):
    seed = trial
    key = jax.random.key(seed)
    key, subkey = jax.random.split(key)
    A, b, x_true = generate_synthetic_data(subkey, m, n, noise_level=0.05)
    A = A.astype(jnp.float64)
    b = b.astype(jnp.float64)
    # A, b, x_true = generate_skewed_synthetic_data(
    #     subkey, m, n, noise_level=0.05, scale=10.0)  # Uncomment here if running experiment on skewed A
    print("For this trial, compared to regular runs updating on log rho, this one has step size of 0.25 for updating in the online part")
    print(f"\n=== Trial {trial+1}/{num_trials} ===")
    summary_dir = f"{root_dir}/summaries_{run_spec}/"
    ensure_dir(summary_dir)
    summary_path = f"{root_dir}/summaries_{run_spec}/summary_{trial}.txt"
    with open(summary_path, "w") as f:
        for loss_type, online, online_type, param in methods:
            print(
                f"\n=== Running online ADMM with loss_type={loss_type}, online={online}, online_type={online_type}, param={param} ===")
            state, rho_final, logs = online_admm(
                A, b, max_it=1000, rho0=rho0, eta=0.05,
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
            # rho_hist[method
            #          ].append(logs["rho_hist"])
            # constraint_violation[method].append(
            #     logs["r_norm_hist"])
            # obj[method].append(logs["obj"])
            # iters_taken[method].append(int(logs["iters"]))
            # objective_hist_fg[method].append(
            #     logs["obj_fg"])

            # Uncomment here if running comparison for jax and numpy -------------------------------------
            rho_hist[(method, "jax")
                     ].append(logs["rho_hist"])
            constraint_violation[(method, "jax")].append(
                logs["r_norm_hist"])
            obj[(method, "jax")].append(logs["obj"])
            iters_taken[(method, "jax")].append(int(logs["iters"]))
            objective_hist_fg[(method, "jax")].append(
                logs["obj_fg"])
            # Uncomment above if running comparison for jax and numpy -------------------------------------

            # Uncomment here if running comparison for jax and numpy -------------------------------------
            epi_pri_hist[(method, "jax")].append(
                logs["eps_pri_hist"])
            epi_dua_hist[(method, "jax")].append(
                logs["eps_dua_hist"])
            s_norm_hist[(method, "jax")].append(
                logs["s_norm_hist"])
            online_loss_hist[(method, "jax")].append(
                logs["online_loss"])
            # print("for jax, the s norm values are:")
            # print(logs["s_norm_hist"])
            # Uncomment above if running comparison for jax and numpy -------------------------------------

            # Uncomment here if running comparison for jax and numpy -------------------------------------
            # run admm online for numpy implementation
            # if loss_type != "lyap":  # skip lyap for numpy
            #     x0 = np.zeros(n)
            #     y0 = np.zeros(n)
            #     lam0 = np.zeros(n)
            #     res = run_admm(A, b, max_iter=1000, rho0=10,
            #                    loss_type='balance' if loss_type == 'bal' else 'sum', online=online, online_mode=online_type if online_type == "finite_diff" else 'analytic', abs_tol=1e-4, rel_tol=1e-3,
            #                    x0=x0, y0=y0, lam0=lam0, alpha=0.05)
            #     rho_hist[(method, "numpy")].append(res["rho"])
            #     constraint_violation[(method, "numpy")].append(res["r"])
            #     obj[(method, "numpy")].append(res["obj"])
            #     iters_taken[(method, "numpy")].append(int(res["iters"]))
            #     objective_hist_fg[(method, "numpy")].append(
            #         res["obj"])  # may need to change
            #     epi_dua_hist[(method, "numpy")].append(
            #         res["eps_dua_hist"])
            #     epi_pri_hist[(method, "numpy")].append(
            #         res["eps_pri_hist"])
            #     s_norm_hist[(method, "numpy")].append(
            #         res["s"])
            #     online_loss_hist[(method, "numpy")].append(
            #         res["L"])
            # print("for numpy, the s norm values are:")
            # print(res["s"])
            # Uncomment above if running comparison for jax and numpy -------------------------------------

    print(
        f"\nSummary of all runs in trial {trial} saved to {summary_path}")
    print(
        f"All plots saved to {exp_root_dir}/loss_<type>_param_<type>/ directories.")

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

plots_dir = os.path.join(exp_root_dir, f"aggregate_plots/")
ensure_dir(plots_dir)

# Uncomment here if running comparison for jax and numpy -------------------------------------
plot_iters_boxplot(
    iters_taken,
    outpath=os.path.join(
        plots_dir, "boxplot_iterations.png"),
    order_keys=ordered_methods
)

saved_paths = plot_objective_by_method(
    obj=obj,
    outdir=os.path.join(plots_dir, "obj_plots"),
    backends=("jax",),
    show_trials=True,
    show_mean=True,
    with_std=True,
    y_log=False
)
print("\nSaved:", *saved_paths, sep="\n  ")

saved_paths_online_loss = plot_loss_by_method(
    loss=online_loss_hist,
    outdir=os.path.join(plots_dir, "online_loss_plots"),
    backends=("jax",),
    show_trials=True,
    show_mean=True,
    with_std=True,
    y_log=False
)

saved_resid = plot_residuals_and_tolerances_by_method(
    r_dict=constraint_violation,
    s_dict=s_norm_hist,           # or None if you don’t have it
    eps_pri_dict=epi_pri_hist,     # or None
    eps_dua_dict=epi_dua_hist,     # or None
    outdir=os.path.join(plots_dir, "residuals_with_tolerances"),
    backends=("jax",),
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


# plot_iters_boxplot(
#     iters_taken,
#     outpath=os.path.join(
#         plots_dir, "boxplot_iterations.png"),
#     order_keys=ordered_methods
# )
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
