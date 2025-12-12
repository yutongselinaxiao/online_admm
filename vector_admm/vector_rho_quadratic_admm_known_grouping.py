# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import NamedTuple, Tuple, Dict, Optional
from exact_grad.quadratic_admm_jax_and_np import *
from exact_grad.plot_helper_exact_grad import *
from online_simple_admm import *
from vector_admm.vector_rho_quadratic_admm import run_online_vector_rho_admm
# from exact_grad.admm_comparison_skewed_data import run_jax_admm_on_data, run_numpy_admm_on_data

import jax
import jax.numpy as jnp
from jax import lax
from tqdm import trange


# ----------------------------
# Utilities
# ----------------------------

def safe_norm(x: jnp.ndarray) -> jnp.ndarray:
    # dtype-aware epsilon to avoid NaNs in logs
    eps = jnp.where(x.dtype == jnp.float64, 1e-12, 1e-6)
    return jnp.sqrt(jnp.sum(x * x) + eps)


def solve_normal_eq(A, R_diag, rhs, tol=1e-6, maxit=200):
    # Solve (A^T A + diag(R_diag)) x = rhs by CG on normal equations
    def matvec(x):
        return A.T @ (A @ x) + R_diag * x
    x0 = jnp.zeros_like(rhs)
    x, _ = jax.scipy.sparse.linalg.cg(
        matvec, rhs, x0=x0, tol=tol, maxiter=maxit)
    return x


# ----------------------------
# Weighted ball projection
#   Project c onto { y : ||y||_2 <= 1 } in the metric induced by R = diag(rho)
#   y_i = (rho_i/(rho_i + nu)) * c_i, with nu >= 0 chosen s.t. sum(...) = 1
# ----------------------------

def _phi(nu: float, rho: jnp.ndarray, c: jnp.ndarray) -> float:
    # φ(nu) = sum_i ((rho_i/(rho_i+nu))^2 c_i^2) - 1
    w = rho / (rho + nu)
    return jnp.sum((w**2) * (c**2)) - 1.0


def _upper_bound_from_cmax(rho: jnp.ndarray, c: jnp.ndarray) -> float:
    # If ||c|| <= 1 : no projection needed; caller will handle
    # Otherwise, a sufficient upper bound for nu is:
    #   nu > rho_max * (sqrt(n)*c_max - 1)
    n = c.shape[0]
    c_max = jnp.max(jnp.abs(c))
    rho_max = jnp.max(rho)
    return rho_max * (jnp.sqrt(n) * c_max - 1.0)


def weighted_ball_project(R_diag: jnp.ndarray,
                          c: jnp.ndarray,
                          iters: int = 50) -> jnp.ndarray:
    """
    Project c onto { y : ||y||_2 <= 1 } in the metric induced by R = diag(R_diag) = diag(rho).
    Uses fixed-iteration bisection (AD-friendly). If ||c|| <= 1, returns c.
    """
    cnorm = jnp.linalg.norm(c)

    def project_case(_):
        rho = R_diag
        n = c.shape[0]
        cmax = jnp.max(jnp.abs(c))
        rho_max = jnp.max(rho)

        # Analytic upper bound from your derivation, with a tiny safety bump.
        ub = rho_max * (jnp.sqrt(n) * cmax - 1.0)
        ub = jnp.maximum(ub, jnp.array(1e-12, dtype=c.dtype)
                         ) + jnp.array(1e-12, dtype=c.dtype)

        lo = jnp.array(0.0, dtype=c.dtype)
        hi = ub

        def bisect_body(_, carry):
            lo, hi = carry
            mid = 0.5 * (lo + hi)
            w = rho / (rho + mid)
            # >0 => move right; <0 => move left
            phi = jnp.sum((w * w) * (c * c)) - 1.0
            lo = jnp.where(phi > 0.0, mid, lo)
            hi = jnp.where(phi > 0.0, hi, mid)
            return (lo, hi)

        lo, hi = lax.fori_loop(0, iters, bisect_body, (lo, hi))
        nu = 0.5 * (lo + hi)
        y = (rho / (rho + nu)) * c
        return y

    return lax.cond(cnorm <= 1.0, lambda _: c, project_case, operand=None)


# ----------------------------
# ADMM State & One-step update
# ----------------------------

class ADMMState(NamedTuple):
    x: jnp.ndarray
    y: jnp.ndarray
    lam: jnp.ndarray  # unscaled dual


def admm_one_step(A: jnp.ndarray,
                  b: jnp.ndarray,
                  state: ADMMState,
                  u: jnp.ndarray) -> Tuple[ADMMState, Dict[str, jnp.ndarray]]:
    """
    One ADMM step with vector rho (through u = log rho)
      x-update: solve (A^T A + R) x = A^T b - lam + R y
      y-update: projection in R-metric
      lam-update: lam += R (x - y)
    Returns new state and a small log dict.
    """
    x, y, lam = state
    rho = jnp.exp(u)                             # (n,)
    R_diag = rho
    # x-update via normal equations (no preconditioner here; for large problems consider CG)
    AtA = A.T @ A
    Atb = A.T @ b
    # Solve (AtA + diag(rho)) x = Atb - lam + diag(rho) y
    diagR = jnp.diag(R_diag)
    lhs = AtA + diagR
    rhs = Atb - lam + R_diag * y
    x_next = jnp.linalg.solve(lhs, rhs)

    # y-update: projection
    c = x_next + (lam / R_diag)  # R^{-1} lam
    y_next = weighted_ball_project(R_diag, c)

    # dual update (unscaled dual)
    lam_next = lam + R_diag * (x_next - y_next)

    # residuals (Boyd-style)
    r = x_next - y_next
    s = R_diag * (y_next - y)

    logs = {
        "r": r,
        "s": s,
        "r_norm": safe_norm(r),
        "s_norm": safe_norm(s),
        "rho": rho,
    }
    return ADMMState(x_next, y_next, lam_next), logs


# ----------------------------
# Rollout loss (for online rho update)
# ----------------------------

def step_loss_from_residuals(r: jnp.ndarray,
                             s: jnp.ndarray,
                             loss_type: str,
                             w_s: float,
                             w_r: float) -> jnp.ndarray:
    R = safe_norm(r)
    S = safe_norm(s)
    if loss_type == "sum":
        # log(w_s ||s||^2 + w_r ||r||^2 + eps)
        eps = jnp.where(r.dtype == jnp.float64, 1e-12, 1e-6)
        return jnp.log(w_s * (S**2) + w_r * (R**2) + eps)
    elif loss_type == "bal":
        # (log||s|| - log||r||)^2
        return (jnp.log(S) - jnp.log(R)) ** 2
    else:
        raise ValueError("loss_type must be 'sum' or 'bal'.")


def step_loss_from_residuals_grouped(
    r: jnp.ndarray,
    s: jnp.ndarray,
    group_ids: jnp.ndarray,
    G: int,                      # <-- new arg
    loss_type: str,
    w_s: float,
    w_r: float,
) -> jnp.ndarray:
    """
    Group-wise version of step_loss_from_residuals.

    We compute group norms:
        R_g = ||r_{G_g}||_2,  S_g = ||s_{G_g}||_2
    then apply the same "sum" / "bal" formula per group and sum over g.
    """
    # Normalize external loss_type ("sum" or "balance") to internal ("sum" or "bal")
    internal_loss_type = "bal" if loss_type in ("bal", "balance") else "sum"

    # DO NOT do this inside JAX tracing:
    # G = int(jnp.max(group_ids)) + 1    <-- remove this line

    # per-coordinate squared residuals
    r2 = r * r
    s2 = s * s

    # group-wise sum of squares: (G,)
    R2_group = jnp.zeros((G,), dtype=r2.dtype).at[group_ids].add(r2)
    S2_group = jnp.zeros((G,), dtype=s2.dtype).at[group_ids].add(s2)

    # group-wise norms
    Rg = jnp.sqrt(R2_group + 1e-12)
    Sg = jnp.sqrt(S2_group + 1e-12)

    if internal_loss_type == "sum":
        eps = jnp.where(r.dtype == jnp.float64, 1e-12, 1e-6)
        Lg = jnp.log(w_s * (Sg**2) + w_r * (Rg**2) + eps)
        return jnp.sum(Lg)

    elif internal_loss_type == "bal":
        z_g = jnp.log(Sg) - jnp.log(Rg)
        return jnp.sum(z_g**2)

    else:
        raise ValueError("loss_type must be 'sum' or 'balance'.")


def rollout_loss(A: jnp.ndarray,
                 b: jnp.ndarray,
                 state0: ADMMState,
                 u: jnp.ndarray,
                 T: int,
                 loss_type: str = "sum",
                 w_s: float = 1.0,
                 w_r: float = 1.0) -> jnp.ndarray:
    """
    Run T ADMM steps at fixed u, starting from state0, and return the final step loss.
    (You can also average across the rollout if desired; here we use the last-step loss.)
    """
    def body_fun(t, carry):
        st, _ = carry
        st_next, logs = admm_one_step(A, b, st, u)
        loss_t = step_loss_from_residuals(
            logs["r"], logs["s"], loss_type, w_s, w_r)
        return (st_next, loss_t)

    init = (state0, jnp.array(0.0, dtype=A.dtype))
    st_T, L_T = lax.fori_loop(0, T, body_fun, init)
    return L_T


def rollout_loss_grouped(
    A: jnp.ndarray,
    b: jnp.ndarray,
    state0: ADMMState,
    u: jnp.ndarray,
    T: int,
    group_ids: jnp.ndarray,
    loss_type: str = "sum",
    w_s: float = 1.0,
    w_r: float = 1.0,
) -> jnp.ndarray:
    # Compute number of groups ONCE, outside JAX tracing
    G = int(group_ids.max()) + 1

    def body_fun(t, carry):
        st, _ = carry
        st_next, logs = admm_one_step(A, b, st, u)
        loss_t = step_loss_from_residuals_grouped(
            logs["r"], logs["s"], group_ids, G, loss_type, w_s, w_r
        )
        return (st_next, loss_t)

    init = (state0, jnp.array(0.0, dtype=A.dtype))
    st_T, L_T = lax.fori_loop(0, T, body_fun, init)
    return L_T


# ----------------------------
# Stopping criteria (Boyd-style)
# ----------------------------

def stopping_thresholds(x: jnp.ndarray,
                        y: jnp.ndarray,
                        lam: jnp.ndarray,
                        eps_abs: float,
                        eps_rel: float) -> Tuple[float, float]:
    n = x.shape[0]
    eps_pri = jnp.sqrt(n) * eps_abs + eps_rel * \
        jnp.maximum(jnp.maximum(safe_norm(x), safe_norm(y)), 1.0)
    eps_dua = jnp.sqrt(n) * eps_abs + eps_rel * safe_norm(lam)
    return eps_pri, eps_dua


# ----------------------------
# Main solver: online vector-rho ADMM (autodiff on rollout loss)
# ----------------------------

class SolverLogs(NamedTuple):
    r_norm_hist: jnp.ndarray
    s_norm_hist: jnp.ndarray
    rho_hist: jnp.ndarray       # shape (K+1, n)
    # if you want to track objective; can be None
    obj_hist: Optional[jnp.ndarray]
    iters: int
    final_state: ADMMState
    epi_dua_hist: jnp.ndarray
    epi_pri_hist: jnp.ndarray
    u_groups: jnp.ndarray       # shape (K+1, G)


# --- Make a rollout loss function that closes over (A,b,T,loss_type,w_s,w_r)
def make_rollout_loss_fn(A, b, T_rollout, loss_type="sum", w_s=1.0, w_r=1.0):
    def loss_fn(u, state0):
        return rollout_loss(
            A, b, state0, u, T=T_rollout,
            loss_type=loss_type, w_s=w_s, w_r=w_r
        )
    return loss_fn


def make_rollout_loss_fn_grouped(
    A: jnp.ndarray,
    b: jnp.ndarray,
    T: int,
    group_ids: jnp.ndarray,
    loss_type: str,
    w_s: float,
    w_r: float,
):
    """
    Factory: returns loss_fn_full(u, state0) that uses group-wise step loss.
    """
    def loss_fn_full(u, state0):
        return rollout_loss_grouped(
            A, b, state0, u, T,
            group_ids=group_ids,
            loss_type=loss_type,
            w_s=w_s,
            w_r=w_r,
        )
    return loss_fn_full


# --- grouped u helpers


def expand_u_from_groups(u_group: jnp.ndarray,
                         group_ids: jnp.ndarray) -> jnp.ndarray:
    """
    Expand group-wise log rho to per-coordinate log rho.

    u_group : (G,)         log rho per group
    group_ids : (n,)       entries in {0, ..., G-1}
    returns : u_full : (n,) with u_full[j] = u_group[group_ids[j]]
    """
    return u_group[group_ids]


def make_group_loss_fn(loss_fn_full, group_ids: jnp.ndarray):
    """
    Wrap a full-space loss L(u_full, state0) into a group-space loss
    L_group(u_group, state0) where u_full = u_group[group_ids].
    """
    def loss_fn_group(u_group, state0):
        u_full = expand_u_from_groups(u_group, group_ids)
        return loss_fn_full(u_full, state0)
    return loss_fn_group


# --- Finite-difference gradient in u = log rho (vectorized, boundary aware)
def fd_grad_u(
    u: jnp.ndarray,
    state0: ADMMState,
    loss_fn,                 # callable (u, state0) -> scalar
    h: float,
    log_rho_min: float,
    log_rho_max: float,
) -> jnp.ndarray:
    """
    Central FD per coordinate with clipping-aware one-sided fallback:
        g_i = (L(u+h e_i) - L(u-h e_i)) / (2h)   if both not clipped
            = (L(u+h e_i) - L(u)) / h           if lower side clipped
            = (L(u) - L(u-h e_i)) / h           if upper side clipped
    """
    n = u.shape[0]
    I = jnp.eye(n, dtype=u.dtype)  # basis vectors as rows

    U_plus = jnp.clip(u + h * I, log_rho_min, log_rho_max)
    U_minus = jnp.clip(u - h * I, log_rho_min, log_rho_max)
    u_col = u  # original

    # Which coordinates hit bounds?
    plus_hit_max = U_plus[jnp.arange(n), jnp.arange(n)] == log_rho_max
    minus_hit_min = U_minus[jnp.arange(n), jnp.arange(n)] == log_rho_min

    # Evaluate losses in batch (vmap over the coordinate index)
    L0 = loss_fn(u_col, state0)

    def loss_on(Urow):
        return loss_fn(Urow, state0)

    L_plus = jax.vmap(loss_on)(U_plus)   # (n,)
    L_minus = jax.vmap(loss_on)(U_minus)  # (n,)

    # Three cases per coordinate
    central = (L_plus - L_minus) / (2.0 * h)
    one_sided_lower = (L_plus - L0) / h
    one_sided_upper = (L0 - L_minus) / h

    # If neither side clipped -> central
    neither = jnp.logical_not(jnp.logical_or(plus_hit_max, minus_hit_min))
    g = jnp.where(neither, central, 0.0)

    # If lower side clipped -> use forward (upper) difference
    g = jnp.where(jnp.logical_and(jnp.logical_not(
        neither), minus_hit_min), one_sided_lower, g)
    # If upper side clipped -> use backward (lower) difference
    g = jnp.where(jnp.logical_and(jnp.logical_not(
        neither), plus_hit_max), one_sided_upper, g)

    return g


# --- Exact gradient via autodiff through the T-step rollout
def exact_grad_u(
    u: jnp.ndarray,
    state0: ADMMState,
    loss_fn,  # callable (u, state0) -> scalar
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    L = loss_fn(u, state0)
    g = jax.grad(lambda uu: loss_fn(uu, state0))(u)
    return L, g


def analytic_grad_u(
    u: jnp.ndarray,
    r: jnp.ndarray,
    s: jnp.ndarray,
    *,
    w_s: float = 1.0,
    w_r: float = 1.0,
    loss_type: str = "bal",
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute the analytic surrogate loss and its exact gradient wrt u = log(rho).
    This gives the same update direction as your analytic pseudo-gradient,
    but is now differentiable (exact grad of surrogate loss).

    Args:
        u: log(rho), shape (n,)
        r, s: per-coordinate residuals (same shape as u) or small vectors
        w_s, w_r: weights for sum-loss version
        loss_type: "bal" (balance) or "sum" (sum loss)

    Returns:
        L: scalar surrogate loss value
        g: gradient wrt u (same shape as u)
    """
    def safe_norm(x, eps_rel=1e-12):
        sq = jnp.sum(x * x)
        eps = eps_rel * (1.0 + sq)
        return jnp.sqrt(sq + eps)

    def balance_g(R, S):
        return 2.0 * (jnp.log(S) - jnp.log(R))

    def sum_g(R, S, w_r=1.0, w_s=1.0):
        num = w_s * (S**2) - w_r * (R**2)
        den = w_s * (S**2) + w_r * (R**2) + 1e-12
        return 2.0 * (num / den)

    # Compute per-coordinate norms (if already 1D, just pass through)
    R = r if r.ndim == 1 else jax.vmap(safe_norm)(r)
    S = s if s.ndim == 1 else jax.vmap(safe_norm)(s)

    # Clip and stop gradients through R,S
    R = jnp.clip(R, 1e-12, 1e12)
    S = jnp.clip(S, 1e-12, 1e12)
    Rc = jax.lax.stop_gradient(R)
    Sc = jax.lax.stop_gradient(S)

    # Compute the per-coordinate pseudo-gradient
    if loss_type == "bal":
        g_coeff = balance_g(Rc, Sc)
    elif loss_type == "sum":
        g_coeff = sum_g(Rc, Sc, w_r=w_r, w_s=w_s)
    else:
        raise ValueError("loss_type must be 'bal' or 'sum'")

    # Define the surrogate loss: L(u) = sum_i g_i * u_i
    def surrogate_loss(u_local):
        return jnp.vdot(g_coeff, u_local)

    # Compute gradient wrt u
    g = jax.grad(surrogate_loss)(u)

    L = surrogate_loss(u)
    return L, g


def online_update_u_group(
    mode: str,                 # "finite_diff", "exact_grad", or "analytic"
    u_group: jnp.ndarray,      # current log rho per group, shape (G,)
    state0: ADMMState,         # starting ADMM state for the rollout
    *,
    loss_fn_group,             # (u_group, state0) -> scalar rollout loss
    eta: float,
    rho_bounds: Tuple[float, float] = (1e-4, 1e4),
    h: float = 1e-2,
    clip_grad: Optional[float] = None,
    # extras needed for analytic mode:
    r: jnp.ndarray,
    s: jnp.ndarray,
    group_ids: jnp.ndarray,
    w_s: float = 1.0,
    w_r: float = 1.0,
    loss_type: str = "balance",   # "sum" or "balance"
):
    # pick a snapshot state0 and u_group_snapshot
    # u_test = u_group      # copy current u_group
    # state_test = state0    # copy current ADMM state

    # log_rho_min = jnp.log(rho_bounds[0])
    # log_rho_max = jnp.log(rho_bounds[1])

    # # exact gradient in group space
    # L_exact, g_exact = exact_grad_u(u_test, state_test, loss_fn_group)

    # # finite difference gradient in group space
    # g_fd = fd_grad_u(u_test, state_test, loss_fn_group,
    #                  h=0.05, log_rho_min=log_rho_min, log_rho_max=log_rho_max)

    # print("g_exact:", np.array(g_exact))
    # print("g_fd:", np.array(g_fd))
    # print("diff:", np.array(g_exact - g_fd))

    log_rho_min = jnp.log(rho_bounds[0])
    log_rho_max = jnp.log(rho_bounds[1])

    if mode == "finite_diff":
        # compute FD gradient in group space
        L = loss_fn_group(u_group, state0)
        g = fd_grad_u(u_group, state0, loss_fn_group,
                      h, log_rho_min, log_rho_max)

    elif mode == "exact_grad":
        # autodiff through rollout in group space
        L, g = exact_grad_u(u_group, state0, loss_fn_group)
        # # --- scale gradient by group size so it's ~average per coordinate ---
        # G = u_group.shape[0]
        # group_sizes = jnp.bincount(group_ids, minlength=G).astype(g.dtype)
        # group_sizes = jnp.maximum(group_sizes, 1.0)  # avoid division by zero

        # # turn "sum of grads over group" into "average grad per coord in group"
        # g = g / group_sizes

    elif mode == "analytic":
        # 1) expand to full-space u and compute full pseudo-gradient
        u_full = expand_u_from_groups(u_group, group_ids)

        # map "balance"/"sum" to analytic_grad_u's "bal"/"sum"
        analytic_loss_type = "bal" if loss_type == "balance" else "sum"

        L_full, g_full = analytic_grad_u(
            u=u_full,
            r=r,
            s=s,
            w_s=w_s,
            w_r=w_r,
            loss_type=analytic_loss_type,
        )

        # 2) aggregate full gradient into group gradient:
        #    dL/d u_group[g] = sum_{j: group_ids[j] = g} dL/d u_full[j]
        G = u_group.shape[0]   # static shape, safe
        g = jnp.zeros((G,), dtype=g_full.dtype).at[group_ids].add(g_full)
        L = L_full

    else:
        raise ValueError(
            "mode must be 'finite_diff', 'exact_grad', or 'analytic'.")

    # optional clipping AFTER scaling
    if clip_grad is not None:
        g = jnp.clip(g, -clip_grad, clip_grad)

    # simple SGD update in group space
    u_group_new = jnp.clip(u_group - eta * g, log_rho_min, log_rho_max)
    return u_group_new, g, L


def run_online_group_rho_admm(
    A: jnp.ndarray,
    b: jnp.ndarray,
    x0: jnp.ndarray,
    y0: jnp.ndarray,
    lam0: jnp.ndarray,
    u_group0: jnp.ndarray,           # log rho initial, shape (G,)
    group_ids: jnp.ndarray,          # shape (n,), entries in {0,...,G-1}
    *,
    max_iters: int = 500,
    T_rollout: int = 5,
    eta: float = 0.01,
    rho_bounds: Tuple[float, float] = (1e-4, 1e4),
    loss_type: str = "sum",          # "sum" or "balance"
    w_s: float = 1.0,
    w_r: float = 1.0,
    eps_abs: float = 1e-4,
    eps_rel: float = 1e-3,
    clip_grad: Optional[float] = None,
    online_mode: str = "exact_grad",  # "finite_diff", "exact_grad", "analytic"
    fd_h: float = 0.05,
    track_objective: bool = True,
    online: bool = True,
) -> SolverLogs:

    n = A.shape[1]
    state = ADMMState(x0, y0, lam0)

    # clip group log rho
    log_rho_min = jnp.log(rho_bounds[0])
    log_rho_max = jnp.log(rho_bounds[1])
    u_group = jnp.clip(u_group0, log_rho_min, log_rho_max)

    # rollout loss in full space
    loss_fn_full = make_rollout_loss_fn(
        A, b, T_rollout, loss_type=loss_type, w_s=w_s, w_r=w_r
    )
    # wrap to group space
    loss_fn_group = make_group_loss_fn(loss_fn_full, group_ids)

    r_hist, s_hist, rho_hist = [], [], []
    epi_pri_hist, epi_dua_hist = [], []
    obj_hist = [] if track_objective else None
    u_groups = [u_group]
    rho_hist.append(jnp.exp(expand_u_from_groups(u_group, group_ids)))

    def objective(x):
        r = A @ x - b
        return 0.5 * jnp.vdot(r, r).real

    for k in trange(max_iters, desc="Online Group-Rho ADMM"):
        # expand log rho per group to per-coordinate
        u_full = expand_u_from_groups(u_group, group_ids)

        # one ADMM step at current u_full
        state, logs = admm_one_step(A, b, state, u_full)

        r_hist.append(logs["r_norm"])
        s_hist.append(logs["s_norm"])
        rho_hist.append(jnp.exp(u_full))
        if track_objective:
            obj_hist.append(objective(state.x))

        # stopping thresholds (same as before)
        eps_pri, eps_dua = stopping_thresholds(
            state.x, state.y, state.lam, eps_abs, eps_rel
        )
        epi_pri_hist.append(eps_pri)
        epi_dua_hist.append(eps_dua)

        stop, stat_err, feas_err = should_stop_projected_kkt(
            state.x,
            A,
            b,
            tol_stat=1e-4,
            tol_feas=1e-6,
            step_size=1e-2,
        )

        if stop:
            iters = k + 1
            break
        if not online:
            continue
        # --- ONLINE UPDATE IN GROUP SPACE ---
        u_group, g_u, L_u = online_update_u_group(
            mode=online_mode,
            u_group=u_group,
            state0=state,
            loss_fn_group=loss_fn_group,
            eta=eta,
            rho_bounds=rho_bounds,
            h=fd_h,
            clip_grad=clip_grad,
            r=logs["r"],
            s=logs["s"],
            group_ids=group_ids,
            w_s=w_s,
            w_r=w_r,
            loss_type=loss_type,
        )
        u_groups.append(u_group)

    else:
        iters = max_iters

    r_hist = jnp.stack(r_hist) if r_hist else jnp.zeros((0,), dtype=A.dtype)
    s_hist = jnp.stack(s_hist) if s_hist else jnp.zeros((0,), dtype=A.dtype)
    rho_hist = jnp.stack(rho_hist) if rho_hist else jnp.zeros(
        (0, n), dtype=A.dtype
    )
    obj_hist = jnp.stack(obj_hist) if obj_hist is not None and len(
        obj_hist
    ) > 0 else None

    return SolverLogs(
        r_norm_hist=r_hist,
        s_norm_hist=s_hist,
        rho_hist=rho_hist,
        obj_hist=obj_hist,
        iters=iters,
        final_state=state,
        epi_pri_hist=epi_pri_hist,
        epi_dua_hist=epi_dua_hist,
        u_groups=u_groups
    )


def run_online_group_rho_admm_grouped_residuals(
    A: jnp.ndarray,
    b: jnp.ndarray,
    x0: jnp.ndarray,
    y0: jnp.ndarray,
    lam0: jnp.ndarray,
    u_group0: jnp.ndarray,           # log rho initial, shape (G,)
    group_ids: jnp.ndarray,          # shape (n,), entries in {0,...,G-1}
    *,
    max_iters: int = 500,
    T_rollout: int = 5,
    eta: float = 0.01,
    rho_bounds: Tuple[float, float] = (1e-4, 1e4),
    loss_type: str = "sum",          # "sum" or "balance"
    w_s: float = 1.0,
    w_r: float = 1.0,
    eps_abs: float = 1e-4,
    eps_rel: float = 1e-3,
    clip_grad: Optional[float] = None,
    online_mode: str = "exact_grad",  # "finite_diff", "exact_grad", "analytic"
    fd_h: float = 0.05,
    track_objective: bool = True,
    online: bool = True,
) -> SolverLogs:

    n = A.shape[1]
    state = ADMMState(x0, y0, lam0)

    # clip group log rho
    log_rho_min = jnp.log(rho_bounds[0])
    log_rho_max = jnp.log(rho_bounds[1])
    u_group = jnp.clip(u_group0, log_rho_min, log_rho_max)

    # rollout loss in full space
    loss_fn_full = make_rollout_loss_fn_grouped(
        A, b, T_rollout, group_ids=group_ids, loss_type=loss_type, w_s=w_s, w_r=w_r
    )
    # wrap to group space
    loss_fn_group = make_group_loss_fn(loss_fn_full, group_ids)

    r_hist, s_hist, rho_hist = [], [], []
    epi_pri_hist, epi_dua_hist = [], []
    obj_hist = [] if track_objective else None
    u_groups = [u_group]
    rho_hist.append(jnp.exp(expand_u_from_groups(u_group, group_ids)))

    def objective(x):
        r = A @ x - b
        return 0.5 * jnp.vdot(r, r).real

    for k in trange(max_iters, desc="Online Group-Rho ADMM"):
        # expand log rho per group to per-coordinate
        u_full = expand_u_from_groups(u_group, group_ids)

        # one ADMM step at current u_full
        state, logs = admm_one_step(A, b, state, u_full)

        r_hist.append(logs["r_norm"])
        s_hist.append(logs["s_norm"])
        rho_hist.append(jnp.exp(u_full))
        if track_objective:
            obj_hist.append(objective(state.x))

        # stopping thresholds (same as before)
        eps_pri, eps_dua = stopping_thresholds(
            state.x, state.y, state.lam, eps_abs, eps_rel
        )
        epi_pri_hist.append(eps_pri)
        epi_dua_hist.append(eps_dua)

        stop, stat_err, feas_err = should_stop_projected_kkt(
            state.x,
            A,
            b,
            tol_stat=1e-4,
            tol_feas=1e-6,
            step_size=1e-2,
        )

        if stop:
            iters = k + 1
            break
        if not online:
            continue
        # --- ONLINE UPDATE IN GROUP SPACE ---
        u_group, g_u, L_u = online_update_u_group(
            mode=online_mode,
            u_group=u_group,
            state0=state,
            loss_fn_group=loss_fn_group,
            eta=eta,
            rho_bounds=rho_bounds,
            h=fd_h,
            clip_grad=clip_grad,
            r=logs["r"],
            s=logs["s"],
            group_ids=group_ids,
            w_s=w_s,
            w_r=w_r,
            loss_type=loss_type,
        )
        u_groups.append(u_group)

    else:
        iters = max_iters

    r_hist = jnp.stack(r_hist) if r_hist else jnp.zeros((0,), dtype=A.dtype)
    s_hist = jnp.stack(s_hist) if s_hist else jnp.zeros((0,), dtype=A.dtype)
    rho_hist = jnp.stack(rho_hist) if rho_hist else jnp.zeros(
        (0, n), dtype=A.dtype
    )
    obj_hist = jnp.stack(obj_hist) if obj_hist is not None and len(
        obj_hist
    ) > 0 else None

    return SolverLogs(
        r_norm_hist=r_hist,
        s_norm_hist=s_hist,
        rho_hist=rho_hist,
        obj_hist=obj_hist,
        iters=iters,
        final_state=state,
        epi_pri_hist=epi_pri_hist,
        epi_dua_hist=epi_dua_hist,
        u_groups=u_groups
    )


def plot_all_rho_trajectories_grouped(
    rho_hist,
    meta,
    *,
    title="Evolution of all rho entries (group-colored)",
    palette=None,
    alpha=0.4,
    linewidth=1.0,
    y_log=False,
    save_path=None,
    debug=False,
):
    """
    Color-code each rho_i trajectory by its data-generation group, using meta['group_ids'].
    Tries different interpretations of meta['perm'] and picks the one that makes rho
    most consistent within groups.
    """
    rho_hist = np.asarray(rho_hist, dtype=float)
    if rho_hist.ndim != 2:
        raise ValueError("rho_hist must be 2D (n_iters, n_dim).")
    n_iters, n_dim = rho_hist.shape

    if "group_ids" not in meta:
        raise ValueError("meta must contain 'group_ids'.")
    group_ids = np.asarray(meta["group_ids"])
    if group_ids.ndim != 1:
        raise ValueError("meta['group_ids'] must be 1D.")
    if len(group_ids) != n_dim:
        raise ValueError(
            f"len(meta['group_ids'])={len(group_ids)} != rho_hist.shape[1]={n_dim}."
        )

    def _max_within_group_diff(col_groups):
        max_diff = 0.0
        for g in np.unique(col_groups):
            idx = np.where(col_groups == g)[0]
            if len(idx) <= 1:
                continue
            block = rho_hist[:, idx]                   # (n_iters, |idx|)
            diffs = block[:, :, None] - block[:, None, :]
            max_diff = max(max_diff, np.max(np.abs(diffs)))
        return float(max_diff)

    # --- choose mapping between columns and groups ---
    candidates = []
    # 0) no perm at all
    candidates.append(("none", group_ids))

    # 1) direct and 2) inverse only if perm exists and matches dimension
    perm = meta.get("perm", None)
    if perm is not None:
        perm = np.asarray(perm)
        if perm.ndim != 1:
            raise ValueError("meta['perm'] must be 1D.")
        if len(perm) != n_dim:
            raise ValueError(
                f"len(meta['perm'])={len(perm)} != rho_hist.shape[1]={n_dim}."
            )
        candidates.append(("direct", group_ids[perm]))
        candidates.append(("inverse", group_ids[np.argsort(perm)]))

    # score each candidate
    scores = []
    for name, cg in candidates:
        score = _max_within_group_diff(cg)
        scores.append((score, name, cg))

    # pick best mapping
    scores.sort(key=lambda t: t[0])
    best_score, best_name, col_groups = scores[0]

    if debug:
        print("perm mapping scores:")
        for score, name, _ in scores:
            print(f"  {name:7s}: max within-group deltarho = {score:.3e}")
        print(f"=> Using '{best_name}' mapping\n")

        print("=== rho-debug with chosen mapping ===")
        for g in np.unique(col_groups):
            idx = np.where(col_groups == g)[0]
            if len(idx) > 1:
                block = rho_hist[:, idx]
                diff_within = np.max(
                    np.abs(block[:, :, None] - block[:, None, :])
                )
                print(
                    f"group {g}: {len(idx)} columns, max within-group |deltarho| = {diff_within:.3e}")
            else:
                print(f"group {g}: {len(idx)} column")

        # across-group mean differences
        unique_groups = sorted(np.unique(col_groups).tolist())
        group_means = {}
        for g in unique_groups:
            idx = np.where(col_groups == g)[0]
            group_means[g] = rho_hist[:, idx].mean(axis=1)
        for i, g1 in enumerate(unique_groups):
            for g2 in unique_groups[i+1:]:
                d = np.max(np.abs(group_means[g1] - group_means[g2]))
                print(
                    f"max |mean_rho_group{g1} - mean_rho_group{g2}| over iters = {d:.3e}")
        print("===================================\n")

    col_groups = np.asarray(col_groups, dtype=int)
    unique_groups = sorted(np.unique(col_groups).tolist())

    # --- choose colors ---
    if palette is None:
        cmap = plt.cm.get_cmap("tab10")
        group_to_color = {g: cmap(i % cmap.N)
                          for i, g in enumerate(unique_groups)}
    elif isinstance(palette, dict):
        missing = [g for g in unique_groups if g not in palette]
        if missing:
            raise ValueError(
                f"palette dict missing colors for groups: {missing}")
        group_to_color = dict(palette)
    else:
        colors = list(palette)
        if len(colors) < len(unique_groups):
            raise ValueError("palette has fewer colors than groups.")
        group_to_color = {g: colors[i] for i, g in enumerate(unique_groups)}

    # --- legend labels with scales/corrs if provided ---
    scales = meta.get("scales", None)
    corrs = meta.get("corrs", None)

    def _group_label(g, count_g):
        parts = [f"group {g}", f"n={count_g}"]
        if isinstance(scales, (list, tuple)) and g < len(scales):
            parts.append(f"scale={scales[g]}")
        if isinstance(corrs, (list, tuple)) and g < len(corrs):
            parts.append(f"corr={corrs[g]}")
        return " (" + ", ".join(parts[1:]) + ")" if len(parts) > 1 else ""

    # --- plot ---
    iters = np.arange(n_iters)
    plt.figure(figsize=(10.5, 6.0))
    legend_added = set()
    for j in range(n_dim):
        g = int(col_groups[j])
        c = group_to_color[g]
        lbl = None
        if g not in legend_added:
            count_g = int(np.sum(col_groups == g))
            lbl = f"group {g}{_group_label(g, count_g)}"
            legend_added.add(g)
        plt.plot(iters, rho_hist[:, j], color=c,
                 alpha=alpha, lw=linewidth, label=lbl)

    if y_log:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho$ value")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved figure to {save_path}")
    else:
        plt.show()


def plot_u_group_trajectories(
    u_group_hist,
    *,
    title="Group-level log rho trajectories",
    group_labels=None,
    y_log=False,
    save_path=None,
):
    """
    Plot group-level u_group trajectories over iterations.

    Parameters
    ----------
    u_group_hist : array-like, shape (n_iters, G)
        u_group[k, g] = log rho of group g at iteration k.

    group_labels : list[str] or None
        Optional list of names for each group. Default: "group 0", "group 1", ...

    y_log : bool
        If True, plot y-axis in log scale (useful if u_group is large differences).

    save_path : str or None
        If provided, saves the figure to this path.
    """
    u_group_hist = np.asarray(u_group_hist)
    if u_group_hist.ndim != 2:
        raise ValueError("u_group_hist must have shape (n_iters, G).")

    n_iters, G = u_group_hist.shape

    if group_labels is None:
        group_labels = [f"group {g}" for g in range(G)]
    if len(group_labels) != G:
        raise ValueError("group_labels must have length G.")

    iters = np.arange(n_iters)

    plt.figure(figsize=(8, 5))
    for g in range(G):
        plt.plot(iters, u_group_hist[:, g], lw=2.2, label=group_labels[g])

    if y_log:
        plt.yscale("log")

    plt.xlabel("Iteration")
    plt.ylabel("log rho (u_group[g])")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()

    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_log_rho_and_u_group(
    rho_hist,
    u_group_hist,
    group_ids,
    *,
    meta=None,
    title="log rho trajectories: full coords vs group u",
    save_path=None,
    alpha_rho=0.25,
    linewidth_rho=0.8,
    linewidth_u=2.3,
):
    """
    Plot log rho_j(k) for all coordinates and log rho_g(k) = u_group[k, g]
    on the same figure.

    Parameters
    ----------
    rho_hist : array-like, shape (n_iters, n_dim)
        Per-coordinate rho trajectories (from solver logs).

    u_group_hist : array-like, shape (n_iters, G)
        Group-level u_group[k, g] = log rho_g trajectories.

    group_ids : array-like, shape (n_dim,)
        Group index for each coordinate j in {0, ..., G-1}.

    meta : dict or None
        Optional. If provided and contains 'perm', will use the same
        logic as your other plotting code to align groups with columns.

    save_path : str or None
        If provided, saves figure here; otherwise does plt.show().

    alpha_rho : float
        Transparency for per-coordinate log rho curves.

    linewidth_rho : float
        Line width for per-coordinate log rho curves.

    linewidth_u : float
        Line width for group-level u_group curves.
    """
    rho_hist = np.asarray(rho_hist)
    u_group_hist = np.asarray(u_group_hist)
    group_ids = np.asarray(group_ids)

    if rho_hist.ndim != 2:
        raise ValueError("rho_hist must be 2D (n_iters, n_dim).")
    if u_group_hist.ndim != 2:
        raise ValueError("u_group_hist must be 2D (n_iters, G).")

    n_iters, n_dim = rho_hist.shape
    n_iters_u, G = u_group_hist.shape
    if n_iters_u != n_iters:
        raise ValueError("rho_hist and u_group_hist must have same n_iters.")

    # --- align group_ids with columns if meta has perm (same convention as before) ---
    if meta is not None and "perm" in meta and meta["perm"] is not None:
        perm = np.asarray(meta["perm"])
        if len(perm) != n_dim:
            raise ValueError("len(meta['perm']) must equal rho_hist.shape[1].")
        col_groups = group_ids[perm]
    else:
        if len(group_ids) != n_dim:
            raise ValueError("len(group_ids) must equal rho_hist.shape[1].")
        col_groups = group_ids

    unique_groups = sorted(np.unique(col_groups).tolist())
    if len(unique_groups) != G:
        # Not fatal, but good to know
        print(f"[warn] number of unique groups in group_ids ({len(unique_groups)}) "
              f"!= u_group_hist.shape[1] ({G}).")

    iters = np.arange(n_iters)

    # color maps: one for rho_j, one for u_group
    cmap_rho = plt.cm.get_cmap("tab10")
    cmap_u = plt.cm.get_cmap("Set1")
    group_to_color_rho = {g: cmap_rho(i % cmap_rho.N)
                          for i, g in enumerate(unique_groups)}
    group_to_color_u = {g: cmap_u(i % cmap_u.N)
                        for i, g in enumerate(unique_groups)}

    plt.figure(figsize=(9, 5.5))

    # --- 1) plot log rho_j for each coordinate, colored by group ---
    log_rho_hist = np.log(rho_hist)

    for j in range(n_dim):
        g = int(col_groups[j])
        c = group_to_color_rho[g]
        plt.plot(
            iters,
            log_rho_hist[:, j],
            color=c,
            alpha=alpha_rho,
            linewidth=linewidth_rho,
        )

    # --- 2) plot u_group[g] (which is already log rho_g) ---
    for g in range(G):
        c = group_to_color_u.get(g, "k")
        plt.plot(
            iters,
            u_group_hist[:, g],
            color=c,
            linewidth=linewidth_u,
            label=f"group {g} (u_group)",
        )

    plt.xlabel("Iteration")
    plt.ylabel("log rho")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


if __name__ == "__main__":
    key = jax.random.key(0)
    m, n = 200, 50
    root_dir = os.path.join("updated_stopping_criteria",
                            "admm_vector_rho_results")
    os.makedirs(root_dir, exist_ok=True)
    plot_dir_0 = os.path.join(
        root_dir, "known_grouping_rho_plots")
    # plot_dir_0 = os.path.join(
    #     plot_dir_0, "added_comparison_for_grouped_residuals_no_avg_grad")
    plot_dir_0 = os.path.join(
        plot_dir_0, "T_rollout_5_eta_1e-2")
    os.makedirs(plot_dir_0, exist_ok=True)

    A, b, x_true, meta = generate_vectorrho_friendly_dataset(
        key, m, n, noise_level=0.05, scales=(0.05, 1.0, 20.0)
    )
    group_ids = meta["group_ids"]          # shape (n,)
    G = int(group_ids.max()) + 1           # should be 3

    # initial group log-rho (e.g., all zeros -> rho = 1)
    u_group0 = jnp.zeros((G,))
    x0 = jnp.zeros(n)
    y0 = jnp.zeros(n)
    lam0 = jnp.zeros(n)
    loss_type = "bal"
    online_type = "finite_diff"
    eta = 1e-2

    methods = [
        # ("bal", "finite_diff"),
        ("bal", "exact_grad"),
        ("sum", "finite_diff"),
        ("sum", "exact_grad"),
        ("bal", "analytic"),
        ("sum", "analytic"),
    ]

    for loss_type, online_type in methods:
        plot_dir = os.path.join(plot_dir_0, f"{loss_type}_{online_type}")
        os.makedirs(plot_dir, exist_ok=True)
        run_spec = f"learning_rate_{eta}"

        logs = run_online_group_rho_admm(
            A=A,
            b=b,
            x0=x0,
            y0=y0,
            lam0=lam0,
            u_group0=u_group0,
            group_ids=group_ids,
            max_iters=500,
            T_rollout=5,
            eta=eta,
            rho_bounds=(1e-4, 1e4),
            loss_type=loss_type,      # or "sum"
            online_mode=online_type,   # or "exact_grad"/"finite_diff"
            clip_grad=1.0,
        )

        plot_all_rho_trajectories_grouped(
            logs.rho_hist,
            meta,
            title=f"Rho Trajectories by Group (Vector rho ADMM, {loss_type} loss, {online_type})",
            y_log=True,
            save_path=os.path.join(
                plot_dir, f"rho_evolution_vector_rho_admm_grouped.png")
        )

        # plot_u_group_trajectories(
        #     logs.u_groups,
        #     title=f"Group-level log rho trajectories (Vector rho ADMM, {loss_type} loss, {online_type})",
        #     y_log=False,
        #     group_labels=["tiny scale", "medium scale", "huge scale"],
        #     save_path=os.path.join(
        #         plot_dir, f"u_group_evolution_vector_rho_admm.png")
        # )

        # rho_last = np.array(logs.rho_hist[-1])      # (n_dim,)
        # u_group_last = np.array(logs.u_groups[-1])  # (G,)
        # # same group_ids used in training
        # group_ids = np.array(meta["group_ids"])

        # for g in range(len(u_group_last)):
        #     mask = (group_ids == g)
        #     print(
        #         "g =", g,
        #         "max diff:", np.max(
        #             np.abs(rho_last[mask] - np.exp(u_group_last[g]))),
        #         "count:", np.sum(mask),
        #     )

        # logs_1 = run_online_group_rho_admm_grouped_residuals(
        #     A=A, b=b, x0=x0, y0=y0, lam0=lam0, u_group0=u_group0,
        #     group_ids=group_ids, max_iters=500, T_rollout=1, eta=eta,
        #     rho_bounds=(1e-4, 1e4), loss_type=loss_type,
        #     online_mode=online_type, clip_grad=1.0
        # )

        # plot_all_rho_trajectories_grouped(
        #     logs_1.rho_hist,
        #     meta,
        #     title=f"Rho Trajectories by Group (Grouped Residuals ADMM, {loss_type} loss, {online_type})",
        #     y_log=True,
        #     save_path=os.path.join(
        #         plot_dir, f"rho_evolution_grouped_residuals.png")
        # )

        # plot_u_group_trajectories(
        #     logs_1.u_groups,
        #     title=f"Group-level log rho trajectories (Grouped Residuals ADMM, {loss_type} loss, {online_type})",
        #     y_log=False,
        #     group_labels=["tiny scale", "medium scale", "huge scale"],
        #     save_path=os.path.join(
        #         plot_dir, f"u_group_evolution_grouped_residuals_admm.png")
        # )

        # # plot_log_rho_and_u_group(
        # #     rho_hist=logs.rho_hist,
        # #     u_group_hist=logs.u_groups,      # whatever you logged per iteration
        # #     group_ids=meta["group_ids"],
        # #     meta=meta,
        # #     title=f"log rho vs u_group ({online_type}, {loss_type} loss)",
        # #     save_path=os.path.join(
        # #         plot_dir, f"logrho_and_u_{online_type}_{loss_type}.png")
        # # )

        logs_2 = run_online_vector_rho_admm(
            A=A, b=b, x0=x0, y0=y0, lam0=lam0, u0=jnp.zeros(n),
            max_iters=500, T_rollout=5, eta=eta, rho_bounds=(1e-4, 1e4),
            loss_type=loss_type, w_s=1.0, w_r=1.0,
            eps_abs=1e-4, eps_rel=1e-3, clip_grad=1.0,
            online_mode=online_type, fd_h=1e-2, track_objective=True,
        )

        plot_all_rho_trajectories_grouped(
            logs_2.rho_hist,
            meta,
            title=f"Rho Trajectories by Group (Vector rho ADMM, {loss_type} loss, {online_type})",
            y_log=True,
            save_path=os.path.join(
                plot_dir, f"rho_evolution_vector_rho_admm_without_A_grouping.png")
        )

        summary_path = f"{plot_dir}/summary.txt"
        with open(summary_path, "w") as f:
            f.write(
                f"=== Summary for group-rho ADMM with "
                f"loss_type={loss_type}, online_type={online_type}, eta={eta} ===\n"
            )

            f.write(f"iterations (grouped vector rho): {logs.iters}\n")
            f.write(f"obj final (grouped vector rho): {logs.obj_hist[-1]}\n")

            f.write(f"iterations (vector rho): {logs_2.iters}\n")
            f.write(f"obj final (vector rho): {logs_2.obj_hist[-1]}\n")
