import jax
import jax.numpy as jnp
from jax import lax
from tqdm import trange
import os
from typing import Tuple, Optional, NamedTuple
from vector_admm.vector_rho_quadratic_admm import ADMMState, admm_one_step, safe_norm, stopping_thresholds, should_stop_projected_kkt, online_update_u, run_online_vector_rho_admm
from exact_grad.quadratic_admm_jax_and_np import generate_vectorrho_friendly_dataset, online_admm
from vector_admm.vector_rho_quadratic_admm import plot_all_rho_trajectories_grouped, plot_all_rho_trajectories
# ------------------------------------------------------------------
# NOTE: this file assumes the following are already defined
#   - ADMMState
#   - admm_one_step(A, b, state, u)
#   - safe_norm
#   - stopping_thresholds
#   - should_stop_projected_kkt
#   - online_update_u
# If they live in another module, import them instead of redefining.
# ------------------------------------------------------------------


# ---------- 1. Per-group residual statistics ----------------------

def group_residual_stats(
    A: jnp.ndarray,           # kept for signature compatibility, unused
    r: jnp.ndarray,
    s: jnp.ndarray,
    group_ids: jnp.ndarray,
    G: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute per-group primal/dual residual norms:

        S_g = ||s_{I_g}||_2
        R_g = ||r_{I_g}||_2

    We ignore A here because in this ADMM formulation the primal residual
    is r = x - y ∈ R^n, not an Ax - z - b-type constraint residual.
    """
    group_ids_int = group_ids.astype(jnp.int32)          # (n,)
    g_idx = jnp.arange(G, dtype=jnp.int32)[:, None]      # (G,1)

    # masks[g, j] = 1 if group_ids[j] == g else 0
    masks = (g_idx == group_ids_int[None, :]).astype(r.dtype)   # (G,n)

    # Mask r and s per group
    r_masked = masks * r[None, :]     # (G,n)
    s_masked = masks * s[None, :]     # (G,n)

    # Per-group norms
    S_g = jax.vmap(safe_norm)(s_masked)   # dual group norms, (G,)
    R_g = jax.vmap(safe_norm)(r_masked)   # primal group norms, (G,)

    return S_g, R_g


# ---------- 2. Group-wise Huber log-balance loss ------------------

def group_balance_loss(
    A: jnp.ndarray,
    r: jnp.ndarray,
    s: jnp.ndarray,
    group_ids: jnp.ndarray,
    G: int,
    *,
    delta: float = 0.5,
    eps: float = 1e-12,
) -> jnp.ndarray:
    S_g, R_g = group_residual_stats(A, r, s, group_ids, G)
    diff = jnp.log(S_g + eps) - jnp.log(R_g + eps)
    abs_diff = jnp.abs(diff)

    quad = 0.5 * diff**2
    lin = delta * (abs_diff - 0.5 * delta)
    huber = jnp.where(abs_diff <= delta, quad, lin)
    return jnp.sum(huber)


# ---------- 3. Preconditioner prior from column scales ------------

def precond_prior_loss(
    u: jnp.ndarray,
    A: jnp.ndarray,
    *,
    lam_prior: float = 1e-2,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """
    L_prior = λ * ||u - u_ref||^2, where u_ref = log( 1 / diag(A^T A) ).
    This anchors log(rho) to a diagonal preconditioner implied by A.

    u  : (n,) log rho (per-coordinate)
    A  : (m, n)
    """
    AtA_diag = jnp.sum(A * A, axis=0)  # (n,)
    rho_ref = 1.0 / (AtA_diag + eps)
    u_ref = jnp.log(rho_ref)
    return lam_prior * jnp.sum((u - u_ref) ** 2)


# ---------- 4. Rollout loss that uses the group losses ------------

def rollout_loss_group(
    A: jnp.ndarray,
    b: jnp.ndarray,
    state0: "ADMMState",
    u: jnp.ndarray,
    T: int,
    group_ids: jnp.ndarray,
    G: int,
    *,
    loss_mode: str = "group_only",   # "group_only" or "group_plus_prior"
    lam_prior: float = 1e-2,
) -> jnp.ndarray:
    """
    Run T ADMM steps at fixed u, starting from state0, and return a
    scalar loss based on group-wise residual balance (plus optional prior).

    loss_mode:
        "group_only"      -> L = L_group_balance
        "group_plus_prior"-> L = L_group_balance + L_prior
    """
    def body_fun(t, carry):
        st, _ = carry
        st_next, logs = admm_one_step(A, b, st, u)
        r_t = logs["r"]
        s_t = logs["s"]

        L_bal = group_balance_loss(A, r_t, s_t, group_ids, G)

        if loss_mode == "group_only":
            L_t = L_bal
        elif loss_mode == "group_plus_prior":
            L_prior = precond_prior_loss(u, A, lam_prior=lam_prior)
            L_t = L_bal + L_prior
        else:
            raise ValueError(
                "loss_mode must be 'group_only' or 'group_plus_prior'.")

        return (st_next, L_t)

    init = (state0, jnp.array(0.0, dtype=A.dtype))
    st_T, L_T = lax.fori_loop(0, T, body_fun, init)
    return L_T


def make_group_rollout_loss_fn(
    A: jnp.ndarray,
    b: jnp.ndarray,
    group_ids: jnp.ndarray,
    T_rollout: int,
    *,
    loss_mode: str = "group_only",
    lam_prior: float = 1e-2,
):
    """
    Factory: returns loss_fn(u, state0) that uses rollout_loss_group.
    """
    G = int(jnp.max(group_ids)) + 1

    def loss_fn(u, state0):
        return rollout_loss_group(
            A, b, state0, u, T=T_rollout,
            group_ids=group_ids,
            G=G,
            loss_mode=loss_mode,
            lam_prior=lam_prior,
        )

    return loss_fn


# ---------- 5. Driver: online vector-ρ ADMM with group loss -------

class GroupSolverLogs(NamedTuple):
    r_norm_hist: jnp.ndarray
    s_norm_hist: jnp.ndarray
    rho_hist: jnp.ndarray        # (K+1, n)
    obj_hist: Optional[jnp.ndarray]
    iters: int
    final_state: "ADMMState"
    epi_dua_hist: jnp.ndarray
    epi_pri_hist: jnp.ndarray


def run_online_vector_rho_admm_group(
    A: jnp.ndarray,
    b: jnp.ndarray,
    x0: jnp.ndarray,
    y0: jnp.ndarray,
    lam0: jnp.ndarray,
    u0: jnp.ndarray,                 # log rho initial, shape (n,)
    group_ids: jnp.ndarray,          # (n,), same for all runs
    *,
    max_iters: int = 500,
    T_rollout: int = 5,
    eta: float = 0.01,
    rho_bounds: Tuple[float, float] = (1e-4, 1e4),
    eps_abs: float = 1e-4,
    eps_rel: float = 1e-3,
    clip_grad: Optional[float] = None,
    online_mode: str = "exact_grad",   # "exact_grad" or "finite_diff" or "analytic"
    fd_h: float = 0.05,
    track_objective: bool = False,
    online: bool = True,
    loss_mode: str = "group_only",     # "group_only" or "group_plus_prior"
    lam_prior: float = 1e-2,
    w_s: float = 1.0,                  # kept for compatibility with analytic mode
    w_r: float = 1.0,
) -> GroupSolverLogs:
    """
    Same interface as run_online_vector_rho_admm, but uses a *group-aware*
    loss for updating u = log rho.

    Choose loss_mode:
        - "group_only"      : pure group log-balance loss
        - "group_plus_prior": group loss + preconditioner prior
    """

    n = A.shape[1]
    state = ADMMState(x0, y0, lam0)
    u = jnp.clip(u0, jnp.log(rho_bounds[0]), jnp.log(rho_bounds[1]))

    # group-based rollout loss
    loss_fn = make_group_rollout_loss_fn(
        A, b, group_ids, T_rollout,
        loss_mode=loss_mode,
        lam_prior=lam_prior,
    )

    def objective(x):
        r = A @ x - b
        return 0.5 * jnp.vdot(r, r).real

    r_hist, s_hist, rho_hist = [], [], []
    epi_pri_hist, epi_dua_hist = [], []
    obj_hist = [] if track_objective else None
    rho_hist.append(jnp.exp(u))

    for k in trange(max_iters, desc=f"Online Vector-Rho ADMM ({loss_mode})"):
        # One ADMM step at current u
        state, logs = admm_one_step(A, b, state, u)

        r_hist.append(logs["r_norm"])
        s_hist.append(logs["s_norm"])
        rho_hist.append(jnp.exp(u))
        if track_objective:
            obj_hist.append(objective(state.x))

        # stopping (KKT-based)
        eps_pri, eps_dua = stopping_thresholds(
            state.x, state.y, state.lam, eps_abs, eps_rel)
        epi_pri_hist.append(eps_pri)
        epi_dua_hist.append(eps_dua)

        stop, stat_err, feas_err = should_stop_projected_kkt(
            state.x, A, b,
            tol_stat=1e-4,
            tol_feas=1e-6,
            step_size=1e-2,
        )
        if stop:
            iters = k + 1
            break

        if not online:
            continue

        # Online update of u = log rho
        u, g_u, L_u = online_update_u(
            mode=online_mode,
            u=u,
            state0=state,
            loss_fn=loss_fn,
            eta=eta,
            rho_bounds=rho_bounds,
            h=fd_h,
            clip_grad=clip_grad,
            r=logs["r"],
            s=logs["s"],
            w_s=w_s,
            w_r=w_r,
            loss_type="bal",      # this is only used in "analytic" mode
        )

    else:
        iters = max_iters

    r_hist = jnp.stack(r_hist) if r_hist else jnp.zeros((0,), dtype=A.dtype)
    s_hist = jnp.stack(s_hist) if s_hist else jnp.zeros((0,), dtype=A.dtype)
    rho_hist = jnp.stack(rho_hist) if rho_hist else jnp.zeros(
        (0, n), dtype=A.dtype)
    obj_hist_arr = (jnp.stack(obj_hist)
                    if obj_hist is not None and len(obj_hist) > 0
                    else None)

    return GroupSolverLogs(
        r_norm_hist=r_hist,
        s_norm_hist=s_hist,
        rho_hist=rho_hist,
        obj_hist=obj_hist_arr,
        iters=iters,
        final_state=state,
        epi_dua_hist=jnp.stack(epi_dua_hist),
        epi_pri_hist=jnp.stack(epi_pri_hist),
    )


if __name__ == "__main__":
    num_trial = 3
    root_dir = os.path.join("updated_stopping_criteria",
                            "admm_vector_rho_results")
    os.makedirs(root_dir, exist_ok=True)
    plot_dir_0 = os.path.join(
        root_dir, "losses_experiments_group_vector_rho_admm_T_rollout_5")
    os.makedirs(plot_dir_0, exist_ok=True)

    for trial in [1, 2]:
        key = jax.random.PRNGKey(trial)
        print(f"\n\n=== Trial {trial+1} / {num_trial} ===")
        A, b, x_true, meta = generate_vectorrho_friendly_dataset(
            key=key, m=200, n=50, noise_level=0.05, scales=(0.05, 1.0, 20.0))

        n = A.shape[1]
        x0 = jnp.zeros(n)
        y0 = jnp.zeros(n)
        lam0 = jnp.zeros(n)
        u0 = jnp.zeros(n)      # log rho = 0 ⇒ rho = 1
        group_ids = meta["group_ids"]          # shape (n,)
        plot_dir = os.path.join(plot_dir_0, f"trial_{trial+1}")
        os.makedirs(plot_dir, exist_ok=True)

        _, _, log_scalar = online_admm(
            A, b,
            max_it=1000,
            rho0=1.0,
            eta=5e-2,
            loss_type="bal",
            param="nu",
            online=True,
            online_type="exact_grad",
            eps_abs=1e-4,
            eps_rel=1e-3,
        )

        plot_all_rho_trajectories(
            log_scalar["rho_hist"][:, None],
            title=f"Rho Trajectories by Group (Scalar nu ADMM, exact_grad, bal loss)",
            save_path=os.path.join(
                plot_dir, f"rho_evolution_scalar_nu_admm_grouped_bal_exact_grad.png")
        )

        logs_group = run_online_vector_rho_admm_group(
            A, b, x0, y0, lam0, u0,
            group_ids=group_ids,
            max_iters=500,
            T_rollout=5,  # when it is 5, it worked well
            eta=0.01,
            loss_mode="group_only",       # or "group_plus_prior"
            lam_prior=1e-2,
            online_mode="exact_grad",     # or "finite_diff"
            clip_grad=10.0,
            track_objective=True,
        )

        plot_all_rho_trajectories_grouped(
            logs_group.rho_hist,
            meta,
            title=f"Rho Trajectories by Group (Vector rho ADMM, exact_grad, group only loss)",
            y_log=True,
            save_path=os.path.join(
                plot_dir, f"rho_evolution_vector_rho_admm_grouped_group_only_exact_grad.png")
        )

        logs_vec = run_online_vector_rho_admm(
            A=A, b=b, x0=x0, y0=y0, lam0=lam0, u0=jnp.zeros(n),
            max_iters=500, T_rollout=5, eta=0.01, rho_bounds=(1e-4, 1e4),
            loss_type="bal", w_s=1.0, w_r=1.0,
            eps_abs=1e-4, eps_rel=1e-3, clip_grad=1.0,
            online_mode="exact_grad", fd_h=1e-2, track_objective=True,
        )

        plot_all_rho_trajectories_grouped(
            logs_vec.rho_hist,
            meta,
            title=f"Rho Trajectories by Group (Vector rho ADMM, exact_grad, bal loss)",
            y_log=True,
            save_path=os.path.join(
                plot_dir, f"rho_evolution_vector_rho_admm_grouped_bal_exact_grad.png")
        )

        summary_path = f"{plot_dir}/summary.txt"
        with open(summary_path, "w") as f:
            f.write(f"iters (group loss): {logs_group.iters}\n")
            f.write(
                f"final objective (group loss): {logs_group.obj_hist[-1] if logs_group.obj_hist is not None else None}\n")
            f.write(f"iters (vector loss): {logs_vec.iters}\n")
            f.write(
                f"final objective (vector loss): {logs_vec.obj_hist[-1] if logs_vec.obj_hist is not None else None}\n")
            f.write(f"iters (scalar nu): {log_scalar['iters']}\n")
            f.write(f"final objective (scalar nu): {log_scalar['obj'][-1]}\n")
