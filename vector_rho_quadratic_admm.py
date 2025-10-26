# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import NamedTuple, Tuple, Dict, Optional
from exact_grad.simple_admm_exact_gradient import *

import jax
import jax.numpy as jnp
from jax import lax, jit, grad
from tqdm import trange


# ----------------------------
# Utilities
# ----------------------------

def safe_norm(x: jnp.ndarray) -> jnp.ndarray:
    # dtype-aware epsilon to avoid NaNs in logs
    eps = jnp.where(x.dtype == jnp.float64, 1e-12, 1e-6)
    return jnp.sqrt(jnp.sum(x * x) + eps)


# ----------------------------
# Weighted ball projection
#   Project c onto { y : ||y||_2 <= 1 } in the metric induced by R = diag(rho)
#   y_i = (rho_i/(rho_i + nu)) * c_i, with nu >= 0 chosen s.t. sum(...) = 1
# ----------------------------

def _phi(nu: float, rho: jnp.ndarray, c: jnp.ndarray) -> float:
    # φ(nu) = sum_i ((ρ_i/(ρ_i+nu))^2 c_i^2) - 1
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
    One ADMM step with vector ρ (through u = log ρ)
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
# Rollout loss (for online ρ update)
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
# Main solver: online vector-ρ ADMM (autodiff on rollout loss)
# ----------------------------

class SolverLogs(NamedTuple):
    r_norm_hist: jnp.ndarray
    s_norm_hist: jnp.ndarray
    rho_hist: jnp.ndarray       # shape (K+1, n)
    # if you want to track objective; can be None
    obj_hist: Optional[jnp.ndarray]
    iters: int
    final_state: ADMMState


# --- Make a rollout loss function that closes over (A,b,T,loss_type,w_s,w_r)
def make_rollout_loss_fn(A, b, T_rollout, loss_type="sum", w_s=1.0, w_r=1.0):
    def loss_fn(u, state0):
        return rollout_loss(
            A, b, state0, u, T=T_rollout,
            loss_type=loss_type, w_s=w_s, w_r=w_r
        )
    return loss_fn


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


# --- Unified online updater for u = log rho  ---------------------------------
def online_update_u(
    mode: str,                 # "finite_diff" or "exact_grad"
    u: jnp.ndarray,            # current log rho
    # start of rollout (typically current ADMM state)
    state0: ADMMState,
    *,
    loss_fn,                   # from make_rollout_loss_fn(...)
    eta: float,
    rho_bounds: Tuple[float, float] = (1e-4, 1e4),
    h: float = 1e-2,
    clip_grad: Optional[float] = None,
):
    log_rho_min = jnp.log(rho_bounds[0])
    log_rho_max = jnp.log(rho_bounds[1])

    if mode == "finite_diff":
        # compute FD gradient; we still report the current L(u)
        L = loss_fn(u, state0)
        g = fd_grad_u(u, state0, loss_fn, h, log_rho_min, log_rho_max)
    elif mode == "exact_grad":
        L, g = exact_grad_u(u, state0, loss_fn)
    else:
        raise ValueError("mode must be 'finite_diff' or 'exact_grad'.")

    if clip_grad is not None:
        g = jnp.clip(g, -clip_grad, clip_grad)

    u_new = jnp.clip(u - eta * g, log_rho_min, log_rho_max)
    return u_new, g, L


# --- Integrate into the main loop --------------------------------------------
def run_online_vector_rho_admm(
    A: jnp.ndarray,
    b: jnp.ndarray,
    x0: jnp.ndarray,
    y0: jnp.ndarray,
    lam0: jnp.ndarray,
    u0: jnp.ndarray,                 # log rho initial, shape (n,)
    *,
    max_iters: int = 500,
    T_rollout: int = 5,
    eta: float = 0.1,
    rho_bounds: Tuple[float, float] = (1e-4, 1e4),
    loss_type: str = "sum",          # "sum" or "balance"
    w_s: float = 1.0,
    w_r: float = 1.0,
    eps_abs: float = 1e-4,
    eps_rel: float = 1e-3,
    clip_grad: Optional[float] = None,
    online_mode: str = "exact_grad",  # or "finite_diff"
    fd_h: float = 1e-2,
    track_objective: bool = False,
) -> SolverLogs:

    n = A.shape[1]
    state = ADMMState(x0, y0, lam0)
    u = jnp.clip(u0, jnp.log(rho_bounds[0]), jnp.log(rho_bounds[1]))

    # build the rollout loss
    loss_fn = make_rollout_loss_fn(
        A, b, T_rollout, loss_type=loss_type, w_s=w_s, w_r=w_r)

    r_hist, s_hist, rho_hist = [], [], []
    obj_hist = [] if track_objective else None

    def objective(x):
        r = A @ x - b
        return 0.5 * jnp.vdot(r, r).real

    for k in trange(max_iters, desc="Online Vector-Rho ADMM"):
        # one ADMM step at current u
        state, logs = admm_one_step(A, b, state, u)

        r_hist.append(logs["r_norm"])
        s_hist.append(logs["s_norm"])
        rho_hist.append(jnp.exp(u))
        if track_objective:
            obj_hist.append(objective(state.x))

        # stopping
        eps_pri, eps_dua = stopping_thresholds(
            state.x, state.y, state.lam, eps_abs, eps_rel)
        if (logs["r_norm"] <= eps_pri) and (logs["s_norm"] <= eps_dua):
            iters = k + 1
            break

        # ---- ONLINE UPDATE (separate function) ----
        u, g_u, L_u = online_update_u(
            mode=online_mode,
            u=u,
            state0=state,
            loss_fn=loss_fn,
            eta=eta,
            rho_bounds=rho_bounds,
            h=fd_h,
            clip_grad=clip_grad,
        )

    else:
        iters = max_iters

    r_hist = jnp.stack(r_hist) if r_hist else jnp.zeros((0,), dtype=A.dtype)
    s_hist = jnp.stack(s_hist) if s_hist else jnp.zeros((0,), dtype=A.dtype)
    rho_hist = jnp.stack(rho_hist) if rho_hist else jnp.zeros(
        (0, n), dtype=A.dtype)
    obj_hist = jnp.stack(obj_hist) if obj_hist is not None and len(
        obj_hist) > 0 else None

    return SolverLogs(
        r_norm_hist=r_hist,
        s_norm_hist=s_hist,
        rho_hist=rho_hist,
        obj_hist=obj_hist,
        iters=iters,
        final_state=state,
    )


A, b, _, _ = generate_vectorrho_friendly_dataset(
    key=jax.random.PRNGKey(0), m=200, n=50, noise_level=0.1)
n = A.shape[1]
x0 = jnp.zeros(n)
y0 = jnp.zeros(n)
lam0 = jnp.zeros(n)
u0 = jnp.log(jnp.ones(n))  # initial rho = 1.0

loss_type = "sum"
online_type = "exact_grad"

_, _, log_scalar = online_admm(
    A, b, max_it=1000, rho0=1.0, eta=5e-2,
    loss_type=loss_type, param="nu", online=True, online_type=online_type, eps_abs=1e-4, eps_rel=1e-3
)

log_vector = run_online_vector_rho_admm(
    A, b, x0, y0, lam0, u0,
    max_iters=200,
    T_rollout=1,
    eta=0.1,
    rho_bounds=(1e-4, 1e4),
    loss_type=loss_type,
    w_s=1.0,
    w_r=1.0,
    eps_abs=1e-4,
    eps_rel=1e-3,
    clip_grad=1.0,
    online_mode=online_type,
    fd_h=1e-2,
    track_objective=True,
)


print("Final objectives (scalar rho):", float(log_scalar["obj"][-1]))
print("Final objectives (vector rho):",
      None if log_vector.obj_hist is None else float(log_vector.obj_hist[-1]))

# shape (K,) or (K,n)
print("Final rho (scalar):", log_scalar["rho_hist"][-1])
print("Final rho (vector):", log_vector.rho_hist[-1])          # shape (n,)

print("Iters (scalar rho):", log_scalar["iters"])
print("Iters (vector rho):", log_vector.iters)
