from typing import NamedTuple, Tuple, Optional, Dict, List
import jax
import jax.numpy as jnp
from jax import lax
from tqdm import trange
import matplotlib.pyplot as plt
import os
import re
import numpy as np
from .plot_helper_exact_grad import *


jax.config.update("jax_enable_x64", True)

# --- small utils ---


def safe_norm(x, eps_rel=1e-12):
    sqnorm = jnp.sum(x * x)
    eps = eps_rel * (1.0 + sqnorm)
    return jnp.sqrt(sqnorm + eps)
    # return jnp.linalg.norm(x)


def proj_unit_ball(v, eps=1e-12):
    norm = jnp.linalg.norm(v)
    scale = 1.0 / jnp.maximum(1.0, norm + eps)
    return v * scale
# --- ADMM state ---


def project_to_unit_ball(x: np.ndarray) -> np.ndarray:
    """
    Euclidean projection of x onto the l2 unit ball.
    If ||x|| <= 1, return x.
    Else return x / ||x||.
    """
    norm_x = np.linalg.norm(x)
    if norm_x <= 1.0:
        return x
    else:
        return x / norm_x


def projected_optimality_error(
    x: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    step_size: float = 1e-2,
):
    """
    Compute a ρ-invariant stationarity/feasibility certificate for:
        min 0.5 ||Ax - b||^2   s.t. ||x|| <= 1.

    Returns:
        stat_err: projected gradient norm (KKT violation)
        feas_err: constraint violation on the unit ball
    """
    # gradient of f(x) = 0.5 ||Ax - b||^2 is A^T (Ax - b)
    grad_f = A.T @ (A @ x - b)

    # take one projected gradient step
    x_step = x - step_size * grad_f
    x_proj = project_to_unit_ball(x_step)

    # projected gradient residual
    stat_err = np.linalg.norm((x - x_proj) / step_size)

    # feasibility residual (should be 0 if inside the ball)
    feas_err = max(0.0, np.linalg.norm(x) - 1.0)

    return stat_err, feas_err


def should_stop_projected_kkt(
    x: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    tol_stat: float = 1e-4,
    tol_feas: float = 1e-6,
    step_size: float = 1e-2,
):
    """
    Return True if the iterate x looks KKT-ish for the constrained problem,
    using a projected-gradient stationarity test and feasibility test.

    This is independent of ADMM's rho.
    """
    stat_err, feas_err = projected_optimality_error(
        x, A, b, step_size=step_size
    )
    return (stat_err <= tol_stat) and (feas_err <= tol_feas), stat_err, feas_err


class ADMMState(NamedTuple):
    x: jnp.ndarray
    y: jnp.ndarray
    lam: jnp.ndarray
    y_prev: jnp.ndarray

# --- single ADMM step with fixed rho (pure, differentiable) ---


def admm_one_step(state: ADMMState, rho: jnp.ndarray,
                  A: jnp.ndarray, b: jnp.ndarray) -> Tuple[ADMMState, Tuple[jnp.ndarray, jnp.ndarray]]:
    """
    One ADMM step at given rho.
    Returns new_state and (r, s) residuals for this step.
    """
    xk, yk, lamk, y_prev = state
    n = xk.shape[0]

    I = jnp.eye(n, dtype=A.dtype)
    M = A.T @ A + rho * I
    h = A.T @ b + rho * yk - lamk
    x_next = jnp.linalg.solve(M, h)

    v = x_next + lamk / rho
    y_next = proj_unit_ball(v)

    lam_next = lamk + rho * (x_next - y_next)

    # residuals at this step
    r_next = x_next - y_next
    s_next = rho * (y_next - yk)

    next_state = ADMMState(x_next, y_next, lam_next, yk)
    return next_state, (r_next, s_next)


def admm_one_step_swapped(state: ADMMState, rho: jnp.ndarray,
                          A: jnp.ndarray, b: jnp.ndarray) -> Tuple[ADMMState, Tuple[jnp.ndarray, jnp.ndarray]]:
    """
    One ADMM step at given rho.
    Returns new_state and (r, s) residuals for this step.
    """
    xk, yk, lamk, y_prev = state
    n = xk.shape[0]

    # 1) y-update (projection) using current xk and lamk
    v_pre = xk + lamk / rho
    y_next = proj_unit_ball(v_pre)

    # 2) x-update using y_next
    I = jnp.eye(n, dtype=A.dtype)
    M = A.T @ A + rho * I
    h = A.T @ b + rho * y_next - lamk
    x_next = jnp.linalg.solve(M, h)

    # 3) dual update
    lam_next = lamk + rho * (x_next - y_next)

    # Residuals (standard ADMM definitions)
    r_next = x_next - y_next
    s_next = rho * (y_next - yk)

    # Keep y_prev as previous y (yk) for the next call
    next_state = ADMMState(x_next, y_next, lam_next, yk)
    return next_state, (r_next, s_next)

# --- step loss (balanced / sum) from residuals ---


def step_loss_from_residuals(
    r: jnp.ndarray,
    s: jnp.ndarray,
    loss_type: str,
    online_type: str,
    w_s: float,
    w_r: float,
    *,
    rho: jnp.ndarray | None = None,
    y: jnp.ndarray | None = None,
    lam: jnp.ndarray | None = None,
    y_star: jnp.ndarray | None = None,
    lam_star: jnp.ndarray | None = None,
) -> jnp.ndarray:
    # clip_res = (1e-12, 1e12)
    # r = jnp.clip(jnp.linalg.norm(r), clip_res[0], clip_res[1])
    # s = jnp.clip(jnp.linalg.norm(s), clip_res[0], clip_res[1])
    # print(f"R: {R}, S: {S}")
    if online_type == "exact_grad":
        r = safe_norm(r)
        s = safe_norm(s)
    else:
        clip_res = (1e-12, 1e12)
        r = jnp.clip(jnp.linalg.norm(r), clip_res[0], clip_res[1])
        s = jnp.clip(jnp.linalg.norm(s), clip_res[0], clip_res[1])

    # print(f"R norm: {r}, S norm: {s}")

    if loss_type == "bal":
        # (log||s|| - log||r||)^2
        return (jnp.log(s) - jnp.log(r))**2
    elif loss_type == "sum":
        # log(w_s ||s||^2 + w_r ||r||^2)
        return jnp.log(w_s * (s**2) + w_r * (r**2) + 1e-12)
    elif loss_type == "lyap":
        assert (rho is not None) and (y is not None) and (lam is not None), \
            "Lyapunov loss needs rho, y, lam."
        # Defaults if references are not provided:
        if y_star is None:
            y_star = jnp.zeros_like(y)
        if lam_star is None:
            lam_star = jnp.zeros_like(lam)

        # V = (1/rho)||lam - lam*||^2 + rho||y - y*||^2
        diff_lam = lam - lam_star
        diff_y = y - y_star
        return (jnp.dot(diff_lam, diff_lam) / (rho + 1e-12)) + \
               (rho * jnp.dot(diff_y, diff_y))
    else:
        raise ValueError("loss_type must be 'bal' or 'sum' or 'lyap'.")


def one_step_loss(rho_scalar, frozen_state: ADMMState,
                  A: jnp.ndarray, b: jnp.ndarray,
                  loss_type: str, online_type: str, w_s: float, w_r: float,
                  rho_clip: Tuple[float, float]):
    """Loss after exactly ONE ADMM step at a given rho with a frozen state."""
    rho_scalar = jnp.maximum(rho_scalar, 1e-8)

    # Run ONE ADMM step (no clipping inside)
    next_state, (r, s) = admm_one_step(frozen_state, rho_scalar, A, b)
    # next_state, (r, s) = admm_one_step_swapped(frozen_state, rho_scalar, A, b)
    # print("r norm, s norm before loss:", jnp.linalg.norm(r), jnp.linalg.norm(s))

    # Compute safe loss
    loss = step_loss_from_residuals(r, s, loss_type, online_type, w_s, w_r,
                                    rho=rho_scalar,
                                    y=next_state.y,
                                    lam=next_state.lam)
    # assert jnp.isfinite(loss), "NaN loss detected"
    return loss
    # print("at state:", frozen_state, "rho:",
    #       rho_scalar, "next_state:", next_state)
    # print("r norm, s norm before loss:", jnp.linalg.norm(r), jnp.linalg.norm(s))
    # return step_loss_from_residuals(
    #     r, s, loss_type, w_s, w_r,
    #     rho=rho_scalar, y=next_state.y, lam=next_state.lam
    # )


def fd_grad_rho(rho_scalar: jnp.ndarray, frozen_state: ADMMState,
                A: jnp.ndarray, b: jnp.ndarray,
                loss_type: str, online_type: str, w_s: float, w_r: float,
                rho_clip: Tuple[float, float],
                h_abs: float = 1e-4, h_rel: float = 1e-2) -> jnp.ndarray:
    """Central-difference dL/drho with safe fallback if clipping collapses."""
    h = jnp.maximum(h_abs, jnp.abs(rho_scalar) * h_rel)
    rho_p = jnp.clip(rho_scalar + h, *rho_clip)
    rho_m = jnp.clip(rho_scalar - h, *rho_clip)

    # fallback to one-sided if both sides collapse
    if float(rho_p) == float(rho_m):
        Lp = one_step_loss(rho_p, frozen_state, A, b,
                           loss_type, online_type, w_s, w_r, rho_clip)
        L0 = one_step_loss(rho_scalar, frozen_state, A, b,
                           loss_type, online_type, w_s, w_r, rho_clip)
        return (Lp - L0) / jnp.maximum(h, 1e-12)

    Lp = one_step_loss(rho_p, frozen_state, A, b,
                       loss_type, online_type, w_s, w_r, rho_clip)
    Lm = one_step_loss(rho_m, frozen_state, A, b,
                       loss_type, online_type, w_s, w_r, rho_clip)
    return (Lp - Lm) / jnp.maximum(rho_p - rho_m, 1e-12)


def fd_grad_nu(nu_scalar: jnp.ndarray, frozen_state: ADMMState,
               A: jnp.ndarray, b: jnp.ndarray,
               loss_type: str, online_type: str, w_s: float, w_r: float,
               rho_clip: Tuple[float, float], nu_clip: Tuple[float, float], s_norm, r_norm,
               h_nu: float = 0.05, rel_step=1e-3) -> jnp.ndarray:
    """Central-difference dL/dnu where rho=exp(nu)."""
    # print("FD grad nu called")
    # print("nu_scalar:", nu_scalar)
    nu0 = jnp.asarray(nu_scalar, dtype=jnp.float64)

    lo, hi = rho_clip
    u_lo, u_hi = jnp.log(jnp.asarray(lo, jnp.float64)), jnp.log(
        jnp.asarray(hi, jnp.float64))

    u_minus = nu0 - h_nu
    u_plus = nu0 + h_nu

    # NumPy's condition: central only if both probes are strictly inside the window.
    use_central = (u_minus >= u_lo) & (u_plus <= u_hi)
    # print("use_central:", use_central, "u_minus:", u_minus,
    #       "u_plus:", u_plus, "u_lo:", u_lo, "u_hi:", u_hi)

    def loss_at_u(u):
        # IMPORTANT: evaluate loss at rho=exp(u) WITHOUT clipping inside one_step_loss.
        # If your one_step_loss currently clips rho, provide a variant that doesn't,
        # or pass a very wide rho_clip here so the probes are distinct.
        rho = jnp.exp(u)
        # print("Evaluating loss at rho:", rho)
        return one_step_loss(rho, frozen_state, A, b, loss_type, online_type, w_s, w_r, rho_clip=rho_clip)

    def central():
        # print("Using central difference")
        # print("u_minus:", u_minus, "u_plus:", u_plus)
        Lm = loss_at_u(u_minus)
        Lp = loss_at_u(u_plus)
        # print("Lm:", Lm, "Lp:", Lp)
        # Denominator is exactly 2*h_nu in the NumPy code
        denom = jnp.maximum(2.0 * h_nu, 1e-12)
        return (Lp - Lm) / denom

    def forward():
        # Clip only the forward probe like NumPy does
        # print("Did not use central difference")
        u_plus_clipped = jnp.clip(u_plus, u_lo, u_hi)
        # print("u_plus_clipped:", u_plus_clipped)
        L0 = loss_at_u(nu0)
        Lp = loss_at_u(u_plus_clipped)
        # print("L0:", L0, "Lp:", Lp)
        denom = jnp.maximum(h_nu, 1e-12)
        return (Lp - L0) / denom

    g_val = central() if use_central else forward()

    if loss_type == "sum":
        r2, s2 = float(r_norm*r_norm), float(s_norm*s_norm)
        g_an = 2.0 * (w_s*s2 - w_r*r2) / (w_s*s2 + w_r*r2 + 1e-12)
        g_val = np.sign(g_an) * min(abs(g_val), 2.0)

    return g_val


def update_rho_residual_balancing(
    rho: jnp.ndarray,
    r: jnp.ndarray,
    s: jnp.ndarray,
    mu: float = 10.0,
    tau_incr: float = 2.0,
    tau_decr: float = 2.0,
):
    """
    Boyd-style residual balancing heuristic for scalar ρ:

        ρ^{k+1} = τ_incr ρ^k   if ||r^k||_2 > μ ||s^k||_2
                = ρ^k/τ_decr   if ||s^k||_2 > μ ||r^k||_2
                = ρ^k          otherwise

    Parameters
    ----------
    rho : scalar jnp.ndarray
        Current ρ^k.
    r, s : jnp.ndarray
        Primal and dual residuals at iteration k.
    mu : float
        Balance factor μ > 1.
    tau_incr, tau_decr : float
        Multiplicative factors > 1.

    Returns
    -------
    rho_new : scalar jnp.ndarray
        Updated ρ^{k+1}.
    """
    norm_r = jnp.linalg.norm(r, ord=2)
    norm_s = jnp.linalg.norm(s, ord=2)

    rho_up = rho * tau_incr
    rho_down = rho / tau_decr

    rho_new = jnp.where(
        norm_r > mu * norm_s,
        rho_up,
        jnp.where(
            norm_s > mu * norm_r,
            rho_down,
            rho,
        ),
    )
    return rho_new


# --- Boyd stopping thresholds for r and s ---


def admm_epsilons(x: jnp.ndarray, y: jnp.ndarray, u: jnp.ndarray,
                  eps_abs=1e-4, eps_rel=1e-3):
    """
    For constraint x - y = 0 and unscaled dual λ, the usual epsilons reduce to:
      eps_pri = sqrt(n)*eps_abs + eps_rel * max(||x||, ||y||, 1)
      eps_dua = sqrt(n)*eps_abs + eps_rel * ||λ||
    """
    n = x.shape[0]
    nrt = jnp.sqrt(n)
    max_term = jnp.maximum(jnp.maximum(
        jnp.linalg.norm(x), jnp.linalg.norm(y)), 1.0)
    eps_pri = nrt * eps_abs + eps_rel * max_term
    eps_dua = nrt * eps_abs + eps_rel * \
        jnp.linalg.norm(u)  # using λ for scaling term here
    return eps_pri, eps_dua

# --- TRUE ONLINE driver ---


def online_admm(
    A: jnp.ndarray,
    b: jnp.ndarray,
    max_it: int = 2000,
    rho0: float = 1.0,
    eta: float = 1e-2,
    online: bool = True,
    online_type: str = "exact_grad",  # "exact_grad" or "finite_diff"
    loss_type: str = "bal",  # "bal" or "sum" or "lyap"
    w_s: float = 1.0, w_r: float = 1.0,
    param: str = "nu",         # "rho" or "nu" (nu = log rho)
    rho_clip: Tuple[float, float] = (1e-4, 1e4),
    gclip: float = 50,
    nu_clip: Tuple[float, float] = (jnp.log(1e-4), jnp.log(1e4)),
    eps_abs: float = 1e-4, eps_rel: float = 1e-3,
    heur_mu: float = 10.0,
    heur_tau_incr: float = 2.0,
    heur_tau_decr: float = 2.0,
):
    """
    Interleaves ADMM steps and rho updates. At each iteration k:
      (state_{k+1}, r_k, s_k) = ADMM_step(state_k; rho_k)
      dL_k/d rho = grad wrt rho of step loss with state_k frozen
      update rho_k -> rho_{k+1}
      check stopping on r_k, s_k (Boyd)
    """
    m, n = A.shape
    z = jnp.zeros(n, dtype=A.dtype)
    state = ADMMState(z, z, z, z)

    rho = jnp.asarray(rho0, dtype=A.dtype)
    nu = jnp.log(rho)
    A = A.astype(jnp.float64)
    b = b.astype(jnp.float64)

    # grad of "one-step loss wrt rho" with the current state frozen
    def one_step_loss(rho_scalar, frozen_state: ADMMState):
        # run exactly ONE ADMM step with that rho and given frozen state
        next_state, (r, s) = admm_one_step(
            frozen_state, rho_scalar, A, b)
        # next_state, (r, s) = admm_one_step_swapped(
        #     frozen_state, rho_scalar, A, b)
        return step_loss_from_residuals(r, s, loss_type, online_type, w_s, w_r, rho=rho_scalar,
                                        y=next_state.y, lam=next_state.lam)

    grad_one_step_loss = jax.grad(one_step_loss)

    rho_hist = [rho0]
    loss_hist = []
    r_hist = []
    s_hist = []
    obj = []
    # inside online_admm, before the loop
    obj_fg = []   # NEW: f(x)+g(z) per iteration
    eps_pri_hist = []
    eps_dua_hist = []
    online_loss = []

    for k in trange(max_it, desc=f"Online ADMM, loss={loss_type}, online={online}, type={online_type}, param={param}"):
        # Take one ADMM step (forward)
        state_next, (r_k, s_k) = admm_one_step(
            state, jnp.clip(rho, *rho_clip), A, b)
        # state_next, (r_k, s_k) = admm_one_step_swapped(
        #     state, jnp.clip(rho, *rho_clip), A, b)
        # if k <= 2:
        #     print("Initial ||r||, ||s||:", float(
        #         jnp.linalg.norm(r_k)), float(jnp.linalg.norm(s_k)))
        #     print("x check", state_next.x, "y check",
        #           state_next.y, "lam check", state_next.lam)
        L_k = one_step_loss(rho, state)  # step loss at this step
        online_loss.append(float(L_k))
        loss_hist.append(float(L_k))
        r_norm = float(jnp.linalg.norm(r_k))
        s_norm = float(jnp.linalg.norm(s_k))
        r_hist.append(r_norm)
        s_hist.append(s_norm)
        obj.append(float(0.5 * jnp.sum((A @ state_next.x - b)**2)))
        f_val = 0.5 * jnp.sum((A @ state_next.x - b) ** 2)
        g_val = jnp.where(jnp.linalg.norm(state_next.y)
                          <= 1.0 + 1e-12, 0.0, jnp.inf)
        obj_fg.append(float(f_val + g_val))

        test_loss = one_step_loss(rho, state_next)
        # print("Initial loss:", test_loss)
        assert jnp.isfinite(test_loss), "Loss NaN before grad"

        if online:
            if online_type == "exact_grad":
                # Compute per-step loss and autodiff grad wrt rho using the *previous* state
                dL_drho = grad_one_step_loss(rho, state)  # gradient
                # print(f"dL_drho (Exact Grad): {dL_drho}")

                # Clip gradient to be safe
                dL_drho = jnp.clip(dL_drho, -gclip, gclip)
                # print(f"Clipped dL_drho: {dL_drho}")

                # Update rho
                if param == "rho":
                    rho = jnp.clip(rho - eta * dL_drho, *rho_clip)
                else:  # scaled form, nu = log rho, so dL/dnu = rho * dL/drho
                    dL_dnu = rho * dL_drho
                    dL_dnu = jnp.clip(dL_dnu, -gclip, gclip)
                    nu = jnp.clip(nu - eta * dL_dnu, *nu_clip)
                    rho = jnp.clip(jnp.exp(nu), *rho_clip)
            elif online_type == "finite_diff":  # finite difference
                if param == "rho":
                    dL_drho = fd_grad_rho(
                        rho, state, A, b, loss_type, online_type, w_s, w_r, rho_clip)
                    dL_drho = jnp.clip(dL_drho, -gclip, gclip)
                    rho = jnp.clip(rho - eta * dL_drho, *rho_clip)
                    nu = jnp.clip(jnp.log(rho), *nu_clip)  # keep in sync
                else:  # param == "nu"
                    dL_dnu = fd_grad_nu(
                        nu, state_next, A, b, loss_type, online_type, w_s, w_r, rho_clip, nu_clip, s_norm, r_norm)
                    # print(f"dL_dnu (FD): {dL_dnu}")
                    dL_dnu = jnp.clip(dL_dnu, -gclip, gclip)
                    nu = jnp.clip(nu - eta * dL_dnu, *nu_clip)
                    rho = jnp.clip(jnp.exp(nu), *rho_clip)
            elif online_type == "analytic":
                r_clip = jnp.clip(r_norm, 1e-12, 1e12)
                s_clip = jnp.clip(s_norm, 1e-12, 1e12)
                if loss_type == "bal":
                    dL_drho = 2.0 * (jnp.log(s_clip) - jnp.log(r_clip))
                elif loss_type == "sum":
                    num = w_s * s_clip**2 - w_r * r_clip**2
                    denom = w_s * s_clip**2 + w_r * r_clip**2 + 1e-12
                    dL_drho = 2.0 * num / denom
                nu = jnp.clip(nu - eta * dL_drho, *nu_clip)
                rho = jnp.clip(jnp.exp(nu), *rho_clip)
            elif online_type == "heuristic":
                # Boyd residual-balancing heuristic (no gradient, no eta)
                rho = update_rho_residual_balancing(
                    rho,
                    r_k,
                    s_k,
                    mu=heur_mu,
                    tau_incr=heur_tau_incr,
                    tau_decr=heur_tau_decr,
                )
                rho = jnp.clip(rho, *rho_clip)
                # keep nu in sync in case you inspect it
                nu = jnp.clip(jnp.log(rho), *nu_clip)
            else:
                raise ValueError(
                    "online_type must be 'exact_grad' or 'finite_diff'")

        # Log & stopping
        rho_hist.append(float(rho))

        # stopping criteria
        eps_pri, eps_dua = admm_epsilons(state_next.x, state_next.y, state_next.lam,
                                         eps_abs=eps_abs, eps_rel=eps_rel)
        eps_pri_hist.append(float(eps_pri))
        eps_dua_hist.append(float(eps_dua))
        # if (r_norm <= float(eps_pri)) and (s_norm <= float(eps_dua)):
        #     state = state_next
        #     break
        stop, stat_err, feas_err = should_stop_projected_kkt(
            state_next.x,  # x^{k+1}
            A,
            b,
            tol_stat=1e-4,
            tol_feas=1e-6,
            step_size=1e-2,
        )

        if stop:
            state = state_next
            iters = k + 1
            break

        # if k <= 2:
        #     print("Eps pri, eps dua:", float(eps_pri), float(eps_dua))
        #     print("Current rho:", float(rho))

        # step state forward
        state = state_next

    else:
        iters = max_it
    logs = {
        "rho_hist": jnp.array(rho_hist),
        "loss_hist": jnp.array(loss_hist),
        "r_norm_hist": jnp.array(r_hist),
        "s_norm_hist": jnp.array(s_hist),
        "iters": iters,
        "obj": jnp.array(obj),
        "obj_fg": jnp.array(obj_fg),  # NEW: f(x)+g(z) per iteration
        "eps_pri_hist": jnp.array(eps_pri_hist),
        "eps_dua_hist": jnp.array(eps_dua_hist),
        "online_loss": jnp.array(online_loss)
    }
    return state, rho, logs


def generate_synthetic_data(key, m, n, noise_level=0.05, seed=0):
    A = jax.random.normal(key, (m, n)) / jnp.sqrt(m)
    x_true = jax.random.normal(key, (n,))
    x_true = x_true / (safe_norm(x_true))
    b = A @ x_true + noise_level * jax.random.normal(key, (m,))
    return A, b, x_true


def generate_skewed_synthetic_data(key, m, n, noise_level=0.05, scale=10.0):
    """
    Generate a synthetic quadratic problem instance where 1/3 of the columns of A
    are scaled by a large factor (default 10), creating anisotropy in the features.

    Args:
        key: jax.random.PRNGKey
        m (int): number of rows
        n (int): number of columns
        noise_level (float): std of additive Gaussian noise
        scale (float): scaling factor for the skewed columns

    Returns:
        A (jnp.ndarray): (m, n) design matrix with skewed columns
        b (jnp.ndarray): (m,) observation vector
        x_true (jnp.ndarray): (n,) ground truth normalized vector
    """
    key_A, key_x, key_noise = jax.random.split(key, 3)
    A = jax.random.normal(key_A, (m, n)) / jnp.sqrt(m)
    num_skewed = n // 3
    A = A.at[:, :num_skewed].multiply(scale)
    x_true = jax.random.normal(key_x, (n,))
    x_true = x_true / jnp.sqrt(jnp.sum(x_true**2))
    b = A @ x_true + noise_level * jax.random.normal(key_noise, (m,))

    return A, b, x_true


def generate_skewed_fixed_snr(key, m, n, noise_level=0.05, scale=10.0):
    """
    Generate a skewed synthetic dataset where 1/3 of the columns of A
    are scaled by 'scale', but the overall signal power (‖A x_true‖)
    and noise level are matched to the unskewed baseline.

    This prevents SNR from changing so that ADMM comparisons are fair.

    Args:
        key: jax.random.PRNGKey
        m (int): number of rows
        n (int): number of columns
        noise_level (float): std of additive Gaussian noise
        scale (float): scaling factor for 1/3 of columns

    Returns:
        A (jnp.ndarray): skewed design matrix (m, n)
        b (jnp.ndarray): observation vector with matched SNR (m,)
        x_true (jnp.ndarray): ground truth normalized vector (n,)
    """
    keyA, keyx, keyn, keyperm = jax.random.split(key, 4)

    # --- Step 1: Base A and x_true ---
    A_base = jax.random.normal(keyA, (m, n)) / jnp.sqrt(m)
    x_true = jax.random.normal(keyx, (n,))
    x_true = x_true / safe_norm(x_true)
    Ax_base = A_base @ x_true
    base_norm = safe_norm(Ax_base)

    # --- Step 2: Apply column scaling to get skewed A ---
    idx = jax.random.permutation(keyperm, n)[: n // 3]  # choose 1/3 columns
    S = jnp.ones((n,))
    S = S.at[idx].set(scale)
    A_skew = A_base * S  # scale columns

    # --- Step 3: Rescale to match overall signal norm ---
    Ax_skew = A_skew @ x_true
    skew_norm = safe_norm(Ax_skew)
    alpha = base_norm / skew_norm  # scaling factor to match signal strength

    # --- Step 4: Generate b with same noise level ---
    noise = noise_level * jax.random.normal(keyn, (m,))
    b = alpha * (A_skew @ x_true) + noise

    return A_skew, b, x_true


def generate_vectorrho_friendly_dataset(
    key,
    m,
    n,
    noise_level=0.05,
    # per-group scales (tiny, medium, huge)
    scales=(0.05, 1.0, 20.0),
    # per-group within-group correlation (near-collinear if close to 1)
    corrs=(0.9, 0.2, 0.9),
    # fractions of columns per group (must sum to 1)
    fracs=(0.3, 0.4, 0.3),
    # sparsity of x_true (fraction nonzero); split half/half across groups 0 and 2
    x_sparsity=0.2,
    # shuffle columns at the end
    permute_columns=True,
    # optional: match a target signal norm ||A x_true|| for fair SNR comparisons
    target_signal_norm=None,
    x_scales=(0.1, 1.0, 5.0),
):
    """
    Make a dataset that is *bad* for scalar rho but *good* for vector rho:
    - 3 groups of columns with very different scales and correlations
    - x_true support split between the smallest- and largest-scale groups

    Returns:
        A : (m,n) design matrix
        b : (m,) observations (A x_true + Gaussian noise)
        x_true : (n,) unit-norm ground-truth vector
        meta : dict with group indices and settings
    """
    keyA, keyx, keyn, keyperm, keysupp = jax.random.split(key, 5)

    # --- group sizes
    fracs = jnp.array(fracs, dtype=jnp.float32)
    assert abs(float(fracs.sum()) - 1.0) < 1e-6, "fracs must sum to 1."
    ns = (fracs * n).round().astype(int)
    # adjust to sum exactly to n
    diff = int(n - ns.sum())
    if diff != 0:
        ns = ns.at[-1].add(diff)
    n0, n1, n2 = int(ns[0]), int(ns[1]), int(ns[2])

    # helper to make a correlated block with column covariance C = (1-ρ)I + ρ 11^T
    def correlated_block(m, ng, corr):
        Z = jax.random.normal(keyA, (m, ng)) / jnp.sqrt(m)  # row-normalized
        if ng == 0:
            return Z
        rho = float(corr)
        C = (1.0 - rho) * jnp.eye(ng) + rho * jnp.ones((ng, ng))
        # Cholesky to mix columns -> within-group correlation
        L = jnp.linalg.cholesky(C)
        return Z @ L

    # --- build 3 groups with different correlations
    A0 = correlated_block(m, n0, corrs[0])
    keyA = jax.random.split(keyA, 2)[0]
    A1 = correlated_block(m, n1, corrs[1])
    keyA = jax.random.split(keyA, 2)[0]
    A2 = correlated_block(m, n2, corrs[2])

    # --- scale groups (anisotropy)
    A0 = A0 * scales[0]
    A1 = A1 * scales[1]
    A2 = A2 * scales[2]

    # --- concat and (optionally) permute columns
    A = jnp.concatenate([A0, A1, A2], axis=1)
    group_ids = jnp.concatenate([
        jnp.zeros((n0,), int), jnp.ones((n1,), int), 2 * jnp.ones((n2,), int)
    ])
    if permute_columns:
        perm = jax.random.permutation(keyperm, n)
        A = A[:, perm]
        group_ids = group_ids[perm]
    else:
        perm = jnp.arange(n)

    # --- build x_true: sparse, with support split between groups 0 & 2
    k = max(1, int(x_sparsity * n))
    # choose k//2 from smallest-scale group (gid=0) and k - k//2 from largest (gid=2)
    idx0_all = jnp.where(group_ids == 0, size=n)[0]
    idx2_all = jnp.where(group_ids == 2, size=n)[0]
    k0 = max(1, k // 2)
    k2 = max(1, k - k0)
    # sample supports (handle cases where groups are small)
    key_s0, key_s2, key_vals = jax.random.split(keysupp, 3)
    idx0 = idx0_all[jax.random.choice(key_s0, idx0_all.shape[0], shape=(
        min(k0, idx0_all.shape[0]),), replace=False)]
    idx2 = idx2_all[jax.random.choice(key_s2, idx2_all.shape[0], shape=(
        min(k2, idx2_all.shape[0]),), replace=False)]
    support = jnp.unique(jnp.concatenate([idx0, idx2]))
    # random coefficients on support
    # x_true = jnp.zeros((n,))
    # vals = jax.random.normal(key_vals, (support.shape[0],))
    # x_true = x_true.at[support].set(vals)
    # x_true = x_true / safe_norm(x_true)
    # generate coefficients with group-dependent variance
    raw_vals = jax.random.normal(key_vals, (support.shape[0],))

    # multiply each coefficient by its group scale
    support_groups = group_ids[support]
    coeff_scales = jnp.array(x_scales)[support_groups]
    scaled_vals = raw_vals * coeff_scales

    # construct x_true
    x_true = jnp.zeros((n,))
    x_true = x_true.at[support].set(scaled_vals)

    # normalize final x_true
    x_true = x_true / safe_norm(x_true)

    # --- observations with optional signal-norm matching
    Ax = A @ x_true
    if target_signal_norm is not None:
        alpha = target_signal_norm / safe_norm(Ax)
        Ax = alpha * Ax
    keyn = jax.random.split(keyn, 2)[0]
    noise = noise_level * jax.random.normal(keyn, (m,))
    b = Ax + noise

    meta = dict(
        group_ids=group_ids,
        perm=perm,
        scales=scales,
        corrs=corrs,
        ns=(n0, n1, n2),
        support=support,
    )
    return A, b, x_true, meta


def generate_heuristic_unfriendly_data(
    key,
    m,
    n,
    noise_level: float = 0.05,
    inner_radius: float = 0.2,
    column_scale_max: float = 3.0,
):
    """
    Dataset designed to be *unfriendly* to residual-balancing heuristic:
      - true solution lies well INSIDE the unit ball (projection mostly inactive)
      - columns of A are mildly anisotropic but not crazy ill-conditioned
      - residual ratio ||r|| / ||s|| tends to stay O(1), rarely exceeding μ (e.g. 10)

    This makes the Boyd heuristic almost never update ρ, while
    your analytic / finite-diff balance-loss still has a useful gradient.
    """
    # split keys so we don't reuse randomness
    key_A, key_x, key_noise = jax.random.split(key, 3)

    # base A similar to your original, but with mild column scaling
    A_base = jax.random.normal(key_A, (m, n)) / jnp.sqrt(m)

    # make columns have a moderate spread in scales (condition-ish)
    # scales go from 1 to column_scale_max across columns
    col_scales = jnp.linspace(1.0, column_scale_max, n)
    A = A_base * col_scales  # broadcast over rows

    # true x: random direction, but scaled to be WELL inside the unit ball
    x_dir = jax.random.normal(key_x, (n,))
    x_dir = x_dir / safe_norm(x_dir)
    x_true = inner_radius * x_dir  # e.g. radius 0.2 << 1

    # response with small noise
    b = A @ x_true + noise_level * jax.random.normal(key_noise, (m,))

    return A, b, x_true


def check_dataset_properties(A, b, x_true, rho=1.0, name="dataset"):
    """
    Inspect important numerical properties of a synthetic dataset.

    Args:
        A (jnp.ndarray): design matrix (m, n)
        b (jnp.ndarray): observation vector (m,)
        x_true (jnp.ndarray): true coefficient vector (n,)
        rho (float): scalar ADMM penalty for conditioning check
        name (str): dataset name
    """
    m, n = A.shape
    Ax = A @ x_true
    noise = b - Ax
    snr = safe_norm(Ax) / (safe_norm(noise) + 1e-12)

    # column norms and anisotropy
    col_norms = jnp.linalg.norm(A, axis=0)
    col_ratio = col_norms.max() / col_norms.min()

    # eigenvalues of AᵀA and condition numbers
    eigvals = jnp.linalg.eigvalsh(A.T @ A)
    lam_min, lam_max = eigvals[0], eigvals[-1]
    cond_A = lam_max / lam_min
    cond_shift = (lam_max + rho) / (lam_min + rho)

    print(f"\n=== {name} ===")
    print(f"A shape: {A.shape}, b shape: {b.shape}")
    print(
        f"||A x_true|| = {safe_norm(Ax):.3e}, noise norm = {safe_norm(noise):.3e}")
    print(f"SNR = {snr:.3f}")
    print(
        f"Column norms: min={col_norms.min():.3e}, max={col_norms.max():.3e}, ratio={col_ratio:.2f}")
    print(f"eig(ATA): min={lam_min:.3e}, max={lam_max:.3e}")
    print(f"kappa(ATA) = {cond_A:.2e}")
    print(f"kappa(ATA + rho*I) (rho={rho}) = {cond_shift:.2e}")
    return {
        "snr": float(snr),
        "col_ratio": float(col_ratio),
        "cond": float(cond_A),
        "cond_shift": float(cond_shift),
        "lam_min": float(lam_min),
        "lam_max": float(lam_max)
    }


# -------- quick usage example --------
if __name__ == "__main__":
    root_dir = os.path.join("updated_stopping_criteria", "scalar_rho")
    os.makedirs(root_dir, exist_ok=True)
    key = jax.random.key(0)
    m, n = 80, 50
    # experiment_dir = os.path.join(
    #     root_dir, "online_admm_experiments_scalar_rho_sum_loss_larger_grad")
    # experiment_dir = os.path.join(
    #     root_dir, "skewed_data_same_eta")
    experiment_dir = os.path.join(
        root_dir, "skewed_data_updated_diff_eta_80_50_fixed_frozen")
    os.makedirs(experiment_dir, exist_ok=True)

    methods = [
        # ("bal", True, "exact_grad", "rho"),
        ("bal", True, "exact_grad", "nu"),
        ("bal", True, "analytic", "nu"),
        # ("sum", True, "exact_grad", "rho"),
        ("sum", True, "exact_grad", "nu"),
        # ("lyap", True, "exact_grad", "rho"),
        # ("lyap", True, "exact_grad", "nu"),
        # ("bal", True, "finite_diff", "rho"),
        ("bal", True, "finite_diff", "nu"),
        # ("sum", True, "finite_diff", "rho"),
        ("sum", True, "finite_diff", "nu"),
        ("sum", True, "analytic", "nu"),
        # ("lyap", True, "finite_diff", "rho"),
        # ("lyap", True, "finite_diff", "nu"),
        ("sum", True, "heuristic", "rho"),
        ("sum", False, "exact_grad", "rho")
    ]

    num_trials = 10
    rho_hist = {m: [] for m in methods}
    constraint_violation = {m: [] for m in methods}
    obj = {m: [] for m in methods}
    iters_taken = {m: [] for m in methods}
    objective_hist_fg = {m: [] for m in methods}

    for trial in range(num_trials):
        seed = trial
        key = jax.random.key(seed)
        key, subkey = jax.random.split(key)
        # A, b, x_true = generate_synthetic_data(subkey, m, n, noise_level=0.05)
        A, b, x_true, meta = generate_vectorrho_friendly_dataset(
            key, m, n, noise_level=0.05, scales=(0.05, 1.0, 20.0))
        # A, b, x_true = generate_heuristic_unfriendly_data(
        #     key=subkey, m=m, n=n, noise_level=0.05, inner_radius=0.2, column_scale_max=3.0)
        print(f"\n=== Trial {trial+1}/{num_trials} ===")

        summary_path = f"{experiment_dir}/summary_{trial}.txt"
        with open(summary_path, "w") as f:
            for loss_type, online, online_type, param in methods:
                if loss_type == "sum":
                    eta = 1
                else:
                    eta = 5e-2
                print(
                    f"\n=== Running online ADMM with loss_type={loss_type}, online={online}, online_type={online_type}, param={param} ===")
                state, rho_final, logs = online_admm(
                    A, b, max_it=1000, rho0=1.0, eta=eta,
                    loss_type=loss_type, param=param, online=online, online_type=online_type, eps_abs=1e-4, eps_rel=1e-3
                )
                # outdir = f"{root_dir}/loss_{loss_type}_online_{online}_online_type_{online_type}_param_{param}" if online == True else f"{root_dir}/offline"
                # import os
                # os.makedirs(outdir, exist_ok=True)
                # plot_rho_vs_iter(
                #     logs["rho_hist"], title="Rho trajectory", outdir=outdir, y_log=True)
                # plot_loss_or_obj_vs_iter(
                #     logs["loss_hist"], label="Step Loss", title="Step Loss trajectory", outdir=outdir)
                # plot_loss_or_obj_vs_iter(
                #     logs["obj"], label="Objective", title="Objective trajectory", outdir=outdir)
                f.write(
                    f"=== Summary for loss_type={loss_type}, online={online}, online_type={online_type}, param={param} ===\n")
                f.write(f"final obj: {float(logs['obj'][-1])}\n")
                f.write(f"final rho: {float(rho_final)}\n")
                f.write(f"iters: {logs['iters']}\n")
                f.write(
                    f"last ||r||, ||s||: {float(logs['r_norm_hist'][-1])}, {float(logs['s_norm_hist'][-1])}\n\n")

                rho_hist[(loss_type, online, online_type, param)
                         ].append(logs["rho_hist"])
                constraint_violation[(loss_type, online, online_type, param)].append(
                    logs["r_norm_hist"])
                obj[(loss_type, online, online_type, param)].append(logs["obj"])
                iters_taken[(loss_type, online, online_type, param)
                            ].append(int(logs["iters"]))
                objective_hist_fg[(loss_type, online, online_type, param)].append(
                    logs["obj_fg"])

        print(
            f"\nSummary of all runs in trial {trial} saved to {summary_path}")
        print(
            f"All plots saved to {experiment_dir}/loss_<type>_param_<type>/ directories.")

    # === AFTER all trials have completed ===
    # Boxplots of FINAL values across trials
    finals_c, finals_o = aggregate_final_metrics(constraint_violation, obj)

    plots_dir = os.path.join(experiment_dir, "aggregate_plots")
    ensure_dir(plots_dir)

    plots_dir = os.path.join(experiment_dir, "aggregate_plots")
    plot_cv_obj_twin_per_method(
        constraint_violation,
        objective_hist_fg,                         # f(x)+g(z)
        outdir=os.path.join(plots_dir, "cv_obj_twin"),
        ylog_cv=True,
        ylog_obj=False,       # flip to True if you want objective on log-scale too
        show_mean_band=True,
        alpha_runs=0.25
    )

    # Box plot of iterations to finish across trials
    ordered_methods = sorted(
        iters_taken.keys(),
        key=lambda k: (
            0 if (not k[1]) else                  # offline first
            1 if (k[2] == "heuristic") else       # heuristic second
            2,                                    # all others last
            k[0],                                 # inside group: loss_type
            k[2],                                 # then online_type
            k[3],                                 # then param (log-rho or rho)
        )
    )

    plot_iters_boxplot(
        iters_taken,
        outpath=os.path.join(plots_dir, "boxplot_iterations.png"),
        order_keys=ordered_methods
    )
    # ρ trajectories: single grand figure with all methods (overlay),
    # plus one figure per method with all runs + mean±std
    plot_rho_trajectories_all(
        rho_hist,
        title=r"ρ Trajectories Across Methods (mean ± std shaded)",
        outpath=os.path.join(plots_dir, "rho_trajectories_all.png"),
        y_log=True,
        show_mean_band=True,
        alpha_runs=0.25
    )

    plot_rho_trajectories_per_method(
        rho_hist,
        outdir=os.path.join(plots_dir, "rho_trajectories_by_method"),
        y_log=True
    )
