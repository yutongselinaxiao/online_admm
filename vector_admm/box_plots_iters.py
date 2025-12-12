import os
import numpy as np
import jax
import jax.numpy as jnp
from collections import defaultdict
from exact_grad.quadratic_admm_jax_and_np import online_admm, generate_vectorrho_friendly_dataset
from exact_grad.plot_helper_exact_grad import *
from vector_admm.vector_rho_quadratic_admm import run_online_vector_rho_admm
from vector_admm.vector_rho_quadratic_admm_known_grouping import run_online_group_rho_admm, plot_all_rho_trajectories_grouped, plot_u_group_trajectories

# assume you already have:
# - generate_vectorrho_friendly_dataset
# - run_online_group_rho_admm
# - run_online_vector_rho_admm
# - online_admm
# - plot_all_rho_trajectories_grouped
# - plot_u_group_trajectories
# - plot_iters_boxplot
# - method_label


# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
n_trials = 5
m, n = 200, 50

# these were in your code
eta_vec = 1e-2        # for vector / group ρ methods
eta_scalar = 5e-2     # from your snippet for scalar ρ

root_dir = os.path.join("updated_stopping_criteria", "admm_vector_rho_results")
os.makedirs(root_dir, exist_ok=True)

plot_dir_0 = os.path.join(
    root_dir, "known_grouping_vs_unknown_grouping_boxplots")
os.makedirs(plot_dir_0, exist_ok=True)

# methods over (loss_type, online_type)
methods = [
    ("bal", "analytic"),
    ("sum", "analytic"),
    # uncomment/extend as you like:
    ("bal", "exact_grad"),
    ("bal", "finite_diff"),
    ("sum", "exact_grad"),
    ("sum", "finite_diff"),
    ("bal", "offline"),
]

# ------------------------------------------------------------------
# STORAGE FOR ITER COUNTS
# key: ((loss_type, online_type), impl)
# impl ∈ {"known_grouping_vec_rho", "unknown_grouping_vec_rho", "scalar_rho"}
# ------------------------------------------------------------------
iters_dict = defaultdict(list)

# ------------------------------------------------------------------
# MAIN EXPERIMENT LOOP
# ------------------------------------------------------------------
for trial in range(n_trials):
    print(f"=== Trial {trial} / {n_trials} ===")
    key = jax.random.PRNGKey(trial)

    A, b, x_true, meta = generate_vectorrho_friendly_dataset(
        key, m, n, noise_level=0.05, scales=(0.05, 1.0, 20.0)
    )
    group_ids = meta["group_ids"]
    G = int(group_ids.max()) + 1

    # initial states
    u_group0 = jnp.zeros((G,))
    x0 = jnp.zeros(n)
    y0 = jnp.zeros(n)
    lam0 = jnp.zeros(n)

    for loss_type, online_type in methods:
        print(f"--- loss_type: {loss_type}, online_type: {online_type} ---")
        plot_dir = os.path.join(
            plot_dir_0,
            f"trial_{trial:03d}_{loss_type}_{online_type}"
        )
        os.makedirs(plot_dir, exist_ok=True)

        # -----------------------------
        # 1) known_grouping_vec_rho
        # -----------------------------
        if online_type != "offline":
            logs = run_online_group_rho_admm(
                A=A,
                b=b,
                x0=x0,
                y0=y0,
                lam0=lam0,
                u_group0=u_group0,
                group_ids=group_ids,
                max_iters=500,
                T_rollout=1,
                eta=eta_vec,
                rho_bounds=(1e-4, 1e4),
                loss_type=loss_type,
                online_mode=online_type,
                clip_grad=1.0,
            )

        else:
            # offline baseline (fixed rho / residual balancing etc.)
            logs = run_online_group_rho_admm(
                A=A,
                b=b,
                x0=x0,
                y0=y0,
                lam0=lam0,
                u_group0=u_group0,
                group_ids=group_ids,
                max_iters=500,
                T_rollout=1,
                eta=eta_vec,
                rho_bounds=(1e-4, 1e4),
                loss_type=loss_type,
                online_mode="analytic",  # won't be used
                clip_grad=1.0,
                online=False,            # <-- important for offline
            )

        iters_dict[((loss_type, online_type), "known_grouping_vec_rho")].append(
            int(logs.iters)
        )

        # plot_all_rho_trajectories_grouped(
        #     logs.rho_hist,
        #     meta,
        #     title=f"[trial {trial}] Rho Trajectories (known grouping, {loss_type} loss, {online_type})",
        #     y_log=True,
        #     save_path=os.path.join(
        #         plot_dir,
        #         f"rho_evolution_known_grouping_{loss_type}_{online_type}.png",
        #     ),
        # )

        # plot_u_group_trajectories(
        #     logs.u_groups,
        #     title=f"[trial {trial}] Group-level log rho (known grouping, {loss_type} loss, {online_type})",
        #     y_log=False,
        #     group_labels=["tiny scale", "medium scale", "huge scale"],
        #     save_path=os.path.join(
        #         plot_dir,
        #         f"u_group_evolution_known_grouping_{loss_type}_{online_type}.png",
        #     ),
        # )

        # -----------------------------
        # 2) unknown_grouping_vec_rho
        # -----------------------------
        if online_type != "offline":
            logs_2 = run_online_vector_rho_admm(
                A=A,
                b=b,
                x0=x0,
                y0=y0,
                lam0=lam0,
                u0=jnp.zeros(n),
                max_iters=500,
                T_rollout=1,
                eta=eta_vec,
                rho_bounds=(1e-4, 1e4),
                loss_type=loss_type,
                w_s=1.0,
                w_r=1.0,
                eps_abs=1e-4,
                eps_rel=1e-3,
                clip_grad=1.0,
                online_mode=online_type,
                track_objective=True,
            )
        else:
            # offline baseline (fixed rho / residual balancing etc.)
            logs_2 = run_online_vector_rho_admm(
                A=A,
                b=b,
                x0=x0,
                y0=y0,
                lam0=lam0,
                u0=jnp.zeros(n),
                max_iters=500,
                T_rollout=1,
                eta=eta_vec,
                rho_bounds=(1e-4, 1e4),
                loss_type=loss_type,
                w_s=1.0,
                w_r=1.0,
                eps_abs=1e-4,
                eps_rel=1e-3,
                clip_grad=1.0,
                online_mode="analytic",  # won't be used
                fd_h=1e-2,
                track_objective=True,
                online=False,          # <-- important for offline
            )

        iters_dict[((loss_type, online_type), "unknown_grouping_vec_rho")].append(
            int(logs_2.iters)
        )

        # plot_all_rho_trajectories_grouped(
        #     logs_2.rho_hist,
        #     meta,
        #     title=f"[trial {trial}] Rho Trajectories (unknown grouping, {loss_type} loss, {online_type})",
        #     y_log=True,
        #     save_path=os.path.join(
        #         plot_dir,
        #         f"rho_evolution_unknown_grouping_{loss_type}_{online_type}.png",
        #     ),
        # )

        # -----------------------------
        # 3) scalar_rho via online_admm
        # -----------------------------
        # online_type can be "analytic", "exact_grad", "finite_diff", "offline", ...
        # for offline scalar ρ, you can set online=False (if supported by your code)
        if online_type == "offline":
            # offline baseline (fixed rho / residual balancing etc.)
            _, _, log_scalar = online_admm(
                A, b,
                max_it=1000,
                rho0=1.0,
                eta=eta_scalar,
                loss_type=loss_type,
                param="nu",
                online=False,              # <-- important for offline
                online_type="analytic",  # <-- won't be used
                eps_abs=1e-4,
                eps_rel=1e-3,
            )
        else:
            # online scalar ρ
            _, _, log_scalar = online_admm(
                A, b,
                max_it=1000,
                rho0=1.0,
                eta=eta_scalar,
                loss_type=loss_type,
                param="nu",
                online=True,
                online_type=online_type,
                eps_abs=1e-4,
                eps_rel=1e-3,
            )

        iters_dict[((loss_type, online_type), "scalar_rho")].append(
            int(log_scalar["iters"])
        )

        # you can also peek at final objective if you want:
        # final_obj_scalar = float(log_scalar["obj"][-1])

        # -----------------------------
        # Optional summary file
        # -----------------------------
        run_spec = f"eta_vec_{eta_vec}_eta_scalar_{eta_scalar}_{online_type}"
        summary_path = os.path.join(plot_dir, f"summary_{run_spec}.txt")
        with open(summary_path, "w") as f:
            f.write(
                f"=== Summary (trial {trial}) loss_type={loss_type}, "
                f"online_type={online_type}, eta_vec={eta_vec}, eta_scalar={eta_scalar} ===\n"
            )
            f.write(f"iterations (known_grouping_vec_rho): {logs.iters}\n")
            f.write(
                f"obj final (known_grouping_vec_rho): {logs.obj_hist[-1]}\n")
            f.write(f"iterations (unknown_grouping_vec_rho): {logs_2.iters}\n")
            f.write(
                f"obj final (unknown_grouping_vec_rho): {logs_2.obj_hist[-1]}\n")
            f.write(f"iterations (scalar_rho): {log_scalar['iters']}\n")
            f.write(f"obj final (scalar_rho): {log_scalar['obj'][-1]}\n")


# ------------------------------------------------------------------
# AFTER ALL TRIALS: BOX PLOT
# ------------------------------------------------------------------
impls = ["known_grouping_vec_rho", "unknown_grouping_vec_rho", "scalar_rho"]
loss_types = ["bal", "sum"]
online_types = ["exact_grad", "finite_diff", "analytic", "offline"]

order_keys = []
for impl in impls:
    for loss_type in loss_types:
        for online_type in online_types:
            k = ((loss_type, online_type), impl)
            if k in iters_dict:
                order_keys.append(k)

boxplot_path = os.path.join(
    plot_dir_0,
    f"iters_boxplot_all_methods_{n_trials}_trials.png"
)
plot_iters_boxplot(
    iters_dict=iters_dict,
    outpath=boxplot_path,
    order_keys=order_keys,
)
print(f"Saved boxplot to: {boxplot_path}")
