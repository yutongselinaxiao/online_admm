# JAX preconditioned ADMM (diagonal metric) for:
#   min 0.5 ||A x - b||^2  s.t.  ||x||_2 <= 1
# Split: x = y.  Metric: R = diag(rho)  (vector-ρ preconditioner)
# ADMM (scaled form, metricized):
#   x^{k+1} = prox_f^R(y^k - u^k)
#   y^{k+1} = prox_{I_B}^R(x^{k+1} + u^k)   (R-metric projection to unit ball)
#   u^{k+1} = u^k + x^{k+1} - y^{k+1}

import jax
import jax.numpy as jnp
from jax import lax
from exact_grad.quadratic_admm_jax_and_np import *
from vector_admm.vector_rho_quadratic_admm import *
from vector_admm.vector_rho_quadratic_admm_known_grouping import *
import pickle


def equalize_rho(AtA_diag, alpha=1.0, rho_min=1e-6, rho_max=1e6):
    """One-shot diagonal equalization: rho_i = alpha * (A^T A)_{ii}."""
    rho = alpha * jnp.clip(AtA_diag, 1e-12, None)
    return jnp.clip(rho, rho_min, rho_max)


def safe_norm(x, eps=1e-12):
    return jnp.sqrt(jnp.sum(x * x) + eps)


def project_unit_ball_Rmetric(c, rho, iters=50):
    """
    R-metric projection onto {y: ||y||_2 <= 1}, with R = diag(rho).
    Closed form via a scalar ν >= 0:
      y_i = (rho_i / (rho_i + ν)) * c_i,
      choose ν so that sum_i ((rho_i/(rho_i+ν))^2 c_i^2) = 1 when ||c||>1.
    """
    cn = safe_norm(c)
    if cn <= 1.0:
        return c

    def phi(nu):
        w = rho / (rho + nu)
        return jnp.sum((w * w) * (c * c)) - 1.0

    # Robust upper bracket for ν (few doublings, AD-friendly)
    n = c.shape[0]
    cmax = jnp.max(jnp.abs(c))
    hi0 = jnp.maximum(1.0, jnp.max(rho) * jnp.sqrt(n) * jnp.maximum(cmax, 1.0))

    def grow(hi):
        return jnp.where(phi(hi) > 0.0, hi * 2.0, hi)
    hi = grow(grow(grow(hi0)))  # up to 3 doublings
    lo = jnp.array(0.0, dtype=c.dtype)

    def body(_, carry):
        lo, hi = carry
        mid = 0.5 * (lo + hi)
        lo = jnp.where(phi(mid) > 0.0, mid, lo)
        hi = jnp.where(phi(mid) > 0.0, hi,  mid)
        return (lo, hi)

    lo, hi = lax.fori_loop(0, iters, body, (lo, hi))
    nu = 0.5 * (lo + hi)
    w = rho / (rho + nu)
    return w * c


def prox_f_quadratic_R(A, b, rho, v, use_cg=False, cg_tol=1e-6, cg_maxit=200):
    """
    prox_f^R(v) = argmin_x 0.5||Ax-b||^2 + 0.5 ||x - v||_R^2
                = (A^T A + R)^{-1}(A^T b + R v)
    """
    AtA = A.T @ A
    Atb = A.T @ b
    Rv = rho * v

    if not use_cg:
        lhs = AtA + jnp.diag(rho)
        rhs = Atb + Rv
        return jnp.linalg.solve(lhs, rhs)

    # Matrix-free CG on (AtA + diag(rho)) x = Atb + Rv
    def matvec(x):
        return A.T @ (A @ x) + rho * x

    def cg(Ax, b, x0):
        r = b - Ax(x0)
        p = r
        rs = r @ r
        x = x0

        def cg_step(carry, _):
            x, r, p, rs = carry
            Ap = Ax(p)
            alpha = rs / (p @ Ap + 1e-18)
            x2 = x + alpha * p
            r2 = r - alpha * Ap
            rs2 = r2 @ r2
            beta = rs2 / (rs + 1e-18)
            p2 = r2 + beta * p
            return (x2, r2, p2, rs2), None
        (x, r, p, rs), _ = lax.scan(cg_step, (x, r, p, rs), None, length=cg_maxit)
        return x

    x0 = jnp.zeros_like(v)
    return cg(matvec, Atb + Rv, x0)


def admm_preconditioned(
    A, b, max_iters=500, alpha=1.0,
    rho_min=1e-6, rho_max=1e6,
    over_relax=1.0,
    use_cg=True, cg_tol=1e-6, cg_maxit=200,
    x0=None,
    eps_abs=1e-4, eps_rel=1e-3,
):
    """
    Preconditioned (diagonal) ADMM with Boyd-style stopping.
    Constraint: x = y, with R-metric prox/updates.
    """
    m, n = A.shape
    x = jnp.zeros(n) if x0 is None else x0
    y = jnp.zeros(n)
    u = jnp.zeros(n)                 # scaled dual
    y_prev = y

    # one-shot diagonal equalization
    AtA_diag = jnp.sum(A * A, axis=0)
    rho = equalize_rho(AtA_diag, alpha=alpha, rho_min=rho_min, rho_max=rho_max)

    r_hist, s_hist, eps_pri_hist, eps_dua_hist = [], [], [], []

    for k in range(max_iters):
        # x-update
        x = prox_f_quadratic_R(A, b, rho, v=(
            y - u), use_cg=use_cg, cg_tol=cg_tol, cg_maxit=cg_maxit)

        # over-relax
        x_hat = over_relax * x + (1.0 - over_relax) * y

        # y-update (R-metric projection to unit ball)
        y_prev = y
        y = project_unit_ball_Rmetric(c=x_hat + u, rho=rho)

        # dual update
        u = u + x_hat - y

        # --- Boyd-style residuals ---
        # primal residual r = x - y
        r = x - y
        r_norm = safe_norm(r)

        # dual residual s = R (y - y_prev)  (R = diag(rho))
        s = rho * (y - y_prev)
        s_norm = safe_norm(s)

        # thresholds
        x_n = safe_norm(x)
        y_n = safe_norm(y)
        # For consensus x=y, eps_pri = sqrt(n)*eps_abs + eps_rel*max(||x||,||y||)
        eps_pri = jnp.sqrt(n) * eps_abs + eps_rel * \
            jnp.maximum(jnp.maximum(x_n, y_n), 1.0)

        # With scaled dual u (λ = R u), eps_dua = sqrt(n)*eps_abs + eps_rel*||λ|| = ... + eps_rel*||R u||
        lam = rho * u
        eps_dua = jnp.sqrt(n) * eps_abs + eps_rel * safe_norm(lam)

        r_hist.append(r_norm)
        s_hist.append(s_norm)
        eps_pri_hist.append(eps_pri)
        eps_dua_hist.append(eps_dua)

        # # stopping
        # if (r_norm <= eps_pri) and (s_norm <= eps_dua):
        #     break
        stop, stat_err, feas_err = should_stop_projected_kkt(
            x,  # x^{k+1}
            A,
            b,
            tol_stat=1e-4,
            tol_feas=1e-6,
            step_size=1e-2,
        )

        if stop:
            break

    logs = {
        "r_norm_hist": jnp.array(r_hist),
        "s_norm_hist": jnp.array(s_hist),
        "eps_pri_hist": jnp.array(eps_pri_hist),
        "eps_dua_hist": jnp.array(eps_dua_hist),
        "iters": k + 1,
        "rho": rho,
        "obj": 0.5 * jnp.sum((A @ x - b) ** 2),
    }
    return x, logs


def update_dict_list(key, logs):
    """
    Append new_list to the list at all the dictionaries for recording the histories
    """
    if isinstance(logs, dict):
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
    else:
        rho_hist[key].append(logs.rho_hist)
        constraint_violation[key].append(logs.r_norm_hist)
        obj[key].append(logs.obj_hist[-1])
        iters_taken[key].append(int(logs.iters))
        objective_hist_fg[key].append(logs.obj_hist)
        epi_pri_hist[key].append(logs.epi_pri_hist)
        epi_dua_hist[key].append(logs.epi_dua_hist)
        s_norm_hist[key].append(logs.s_norm_hist)


if __name__ == "__main__":
    # Simple test
    import numpy as np
    root_dir = os.path.join("updated_stopping_criteria",
                            "benchmarks/diagonal_scaling_admm_results_grouped_vec_rho")
    os.makedirs(root_dir, exist_ok=True)

    desc = "all_methods_5_trials_updated_data_gen"
    checkpoint_path = os.path.join(root_dir, f"logs_{desc}.pkl")
    tmp_path = checkpoint_path + ".tmp"

    m, n = 80, 50
    num_trials = 3

    backends = ["diagonal_scaling",
                "scalar_online",
                "vector_online_grouped",
                "offline"]

    methods = [
        ("bal", "finite_diff"),
        ("sum", "finite_diff"),
        ("bal", "exact_grad"),
        ("sum", "exact_grad"),
        ("bal", "analytic"),
        ("sum", "analytic"),
    ]

    rho_hist = {}
    constraint_violation = {}
    obj = {}
    iters_taken = {}
    objective_hist_fg = {}
    epi_pri_hist = {}
    epi_dua_hist = {}
    s_norm_hist = {}
    online_loss_hist = {}

    for b in backends:
        for method in methods:
            key = (method, b) if (
                b != "diagonal_scaling" and b != "offline") else ((None, None), b)
            rho_hist[key] = []
            constraint_violation[key] = []
            obj[key] = []
            iters_taken[key] = []
            objective_hist_fg[key] = []
            epi_pri_hist[key] = []
            epi_dua_hist[key] = []
            s_norm_hist[key] = []
            online_loss_hist[key] = []

    print(rho_hist.keys())

    for trial in range(3, num_trials+3):
        seed = trial
        key = jax.random.key(seed)
        key, subkey = jax.random.split(key)

        # generated skewed dataset
        A, b, _, meta = generate_vectorrho_friendly_dataset(
            key, m=200, n=50, noise_level=0.1)
        x0 = jnp.zeros(n)
        y0 = jnp.zeros(n)
        lam0 = jnp.zeros(n)
        u0 = jnp.log(jnp.ones(n))
        group_ids = meta["group_ids"]          # shape (n,)
        G = int(group_ids.max()) + 1           # should be 3
        # initial group log-rho (e.g., all zeros -> rho = 1)
        u_group0 = jnp.zeros((G,))

        # for each problem, run it through diagonal scalling, offline
        x_sol, log = admm_preconditioned(A, b, max_iters=500, alpha=1.0,
                                         rho_min=1e-6, rho_max=1e6,
                                         over_relax=1.5,
                                         use_cg=True, cg_tol=1e-6, cg_maxit=100)
        update_dict_list(((None, None), "diagonal_scaling"), log)

        _, _, log_offline = online_admm(A, b, max_it=500, rho0=1.0, eta=5e-2,
                                        online=False,
                                        loss_type="bal", online_type="finite_diff", param="nu")
        update_dict_list(((None, None), "offline"), log_offline)
        # then also have (bal, sum) x (finite_diff, exact_grad) X (scalar, vector) for each problem
        for loss_type, online_type in methods:
            _, _, log_jax = online_admm(A, b, max_it=500, rho0=1.0, eta=5e-2,
                                        loss_type=loss_type, online_type=online_type, param="nu")
            update_dict_list(
                ((loss_type, online_type), "scalar_online"), log_jax)
            # log_vector = run_online_vector_rho_admm(
            #     A, b, x0, y0, lam0, u0,
            #     max_iters=200,
            #     T_rollout=1,
            #     eta=0.001,
            #     rho_bounds=(1e-4, 1e4),
            #     loss_type=loss_type,
            #     w_s=1.0,
            #     w_r=1.0,
            #     eps_abs=1e-4,
            #     eps_rel=1e-3,
            #     clip_grad=1.0,
            #     online_mode=online_type,
            #     fd_h=1e-3,
            #     track_objective=True,
            # )
            logs_vector_grouped = run_online_group_rho_admm(
                A=A,
                b=b,
                x0=x0,
                y0=y0,
                lam0=lam0,
                u_group0=u_group0,
                group_ids=group_ids,
                max_iters=500,
                T_rollout=5,
                eta=0.01,
                rho_bounds=(1e-4, 1e4),
                loss_type=loss_type,      # or "sum"
                online_mode=online_type,   # or "exact_grad"/"finite_diff"
                clip_grad=1.0,
            )
            update_dict_list(
                ((loss_type, online_type), "vector_online_grouped"), logs_vector_grouped)

            with open(tmp_path, "wb") as f:
                pickle.dump({
                    "rho_hist": rho_hist,
                    "constraint_violation": constraint_violation,
                    "obj": obj,
                    "iters_taken": iters_taken,
                    "objective_hist_fg": objective_hist_fg,
                    "epi_pri_hist": epi_pri_hist,
                    "epi_dua_hist": epi_dua_hist,
                    "s_norm_hist": s_norm_hist,
                }, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Atomic move — replaces old file in a single operation
        os.replace(tmp_path, checkpoint_path)

    plots_dir = os.path.join(root_dir, f"aggregate_plots_{desc}")
    ensure_dir(plots_dir)

    # print(constraint_violation.keys())

    plot_cv_obj_twin_per_method_versatile(
        constraint_violation,
        objective_hist_fg,                         # f(x)+g(z)
        outdir=os.path.join(plots_dir, "cv_obj_twin"),
        ylog_cv=True,
        ylog_obj=False,       # flip to True if you want objective on log-scale too
        show_mean_band=True,
        alpha_runs=0.25
    )

    # Box plot of iterations to finish across trials
    ordered_methods = sorted(iters_taken.keys(), key=lambda k: (
        k[1], k[0][0], k[0][1]))  # (loss, online_type, param, online)
    print("iters_taken:", iters_taken)
    plot_iters_boxplot(
        iters_taken,
        outpath=os.path.join(plots_dir, "boxplot_iterations.png"),
        order_keys=ordered_methods
    )
    # ρ trajectories: single grand figure with all methods (overlay),
    # plus one figure per method with all runs + mean±std
    # plot_rho_trajectories_all_versatille(
    #     rho_hist,
    #     title=r"rho Trajectories Across Methods (mean ± std shaded)",
    #     outpath=os.path.join(plots_dir, "rho_trajectories_all.png"),
    #     y_log=True,
    #     show_mean_band=True,
    #     alpha_runs=0.25
    # )

    # plot_rho_trajectories_per_method_versatille(
    #     rho_hist,
    #     outdir=os.path.join(plots_dir, "rho_trajectories_by_method"),
    #     y_log=True
    # )

    # print(f"Trial {trial}:---------------------------------------------")
    # print("diagonal scaling iteration count:", len(log["r_norm_hist"]))
    # print("diagonal scaling final objective:",
    #       0.5 * jnp.sum((A @ x_sol - b) ** 2))
    # print("online_admm (bal loss, finite_diff) iteration count:",
    #       len(log_jax[2]["r_norm_hist"]))
    # print("online_admm (bal loss, finite_diff) final objective:",
    #       log_jax[2]["obj"][-1])
    # print("offline_admm (bal loss, finite_diff) iteration count:",
    #       len(log_offline[2]["r_norm_hist"]))
    # print("offline_admm (bal loss, finite_diff) final objective:",
    #       log_offline[2]["obj"][-1])
    # print("vector_rho_admm (bal loss, finite_diff) iteration count:",
    #       len(log_vector.rho_hist))
    # print("vector_rho_admm (bal loss, finite_diff) final objective:",
    #       log_vector.obj_hist[-1])

    # cond_original = np.linalg.cond(A.T @ A)
    # rho = equalize_rho(jnp.sum(A * A, axis=0), alpha=1.0,
    #                    rho_min=1e-6, rho_max=1e6)
    # R = np.diag(rho)
    # AR = A @ np.linalg.inv(np.sqrt(R))
    # cond_scaled = np.linalg.cond(AR.T @ AR)
    # print(cond_original, cond_scaled)
