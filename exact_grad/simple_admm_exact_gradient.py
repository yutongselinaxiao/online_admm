# from typing import NamedTuple, Tuple, Optional, Dict, List
# import jax
# import jax.numpy as jnp
# from jax import lax
# from tqdm import trange
# import matplotlib.pyplot as plt
# import os
# import re
# import numpy as np
# from exact_grad.plot_helper_exact_grad import *
# from online_simple_admm import *


# jax.config.update("jax_enable_x64", True)

# # --- small utils ---
# root_dir = "exact_gradient_results"
# os.makedirs(root_dir, exist_ok=True)


# def safe_norm(x):
#     # eps = 1e-12 if x.dtype == jnp.float64 else 1e-6
#     # return jnp.sqrt(jnp.sum(x * x) + eps)
#     return jnp.linalg.norm(x)


# def proj_unit_ball(v):
#     nrm = safe_norm(v)
#     return lax.cond(nrm <= 1.0,
#                     lambda _: v,
#                     lambda _: v / nrm,
#                     operand=None)


# def proj_l2_ball(v, radius=1.0, eps=1e-12):
#     nrm = jnp.linalg.norm(v)
#     scale = jnp.minimum(1.0, radius / (nrm + eps))
#     return scale * v

# # --- ADMM state ---


# class ADMMState(NamedTuple):
#     x: jnp.ndarray
#     y: jnp.ndarray
#     lam: jnp.ndarray
#     y_prev: jnp.ndarray

# # --- single ADMM step with fixed rho (pure, differentiable) ---


# def admm_one_step(state: ADMMState, rho: jnp.ndarray,
#                   A: jnp.ndarray, b: jnp.ndarray) -> Tuple[ADMMState, Tuple[jnp.ndarray, jnp.ndarray]]:
#     """
#     One ADMM step at given rho.
#     Returns new_state and (r, s) residuals for this step.
#     """
#     xk, yk, lamk, y_prev = state

#     # enforce fp64 everywhere
#     DT = jnp.float64
#     A = A.astype(DT)
#     b = b.astype(DT)
#     xk = xk.astype(DT)
#     yk = yk.astype(DT)
#     lamk = lamk.astype(DT)
#     rho = jnp.asarray(rho, DT)

#     d = A.shape[1]
#     I = jnp.eye(d, dtype=DT)

#     # x-update: (A^T A + rho I) x = A^T b + rho y - lam
#     M = A.T @ A + rho * I
#     h = A.T @ b + rho * yk - lamk
#     x_next = jnp.linalg.solve(M, h)

#     # y-update: projection onto L2 ball of radius
#     v = x_next + lamk / rho
#     y_next = proj_l2_ball(v, radius=1.0)

#     # lambda update (unscaled)
#     lam_next = lamk + rho * (x_next - y_next)

#     # residuals
#     r_next = x_next - y_next
#     s_next = rho * (y_next - yk)  # keep same sign convention as NumPy

#     # store current y as y_prev
#     next_state = ADMMState(x_next, y_next, lam_next, yk)
#     return next_state, (r_next, s_next)

# # --- step loss (balanced / sum) from residuals ---


# def step_loss_from_residuals(
#     r: jnp.ndarray,
#     s: jnp.ndarray,
#     loss_type: str,
#     w_s: float,
#     w_r: float,
#     *,
#     rho: jnp.ndarray | None = None,
#     y: jnp.ndarray | None = None,
#     lam: jnp.ndarray | None = None,
#     y_star: jnp.ndarray | None = None,
#     lam_star: jnp.ndarray | None = None,
# ) -> jnp.ndarray:
#     R = safe_norm(r)
#     S = safe_norm(s)
#     if loss_type == "bal":
#         # (log||s|| - log||r||)^2
#         # print(f"R: {R}, S: {S}")
#         return (jnp.log(S) - jnp.log(R))**2
#     elif loss_type == "sum":
#         # log(w_s ||s||^2 + w_r ||r||^2)
#         return jnp.log(w_s * (S**2) + w_r * (R**2))
#     elif loss_type == "lyap":
#         assert (rho is not None) and (y is not None) and (lam is not None), \
#             "Lyapunov loss needs rho, y, lam."
#         # Defaults if references are not provided:
#         if y_star is None:
#             y_star = jnp.zeros_like(y)
#         if lam_star is None:
#             lam_star = jnp.zeros_like(lam)

#         # V = (1/rho)||lam - lam*||^2 + rho||y - y*||^2
#         diff_lam = lam - lam_star
#         diff_y = y - y_star
#         return (jnp.dot(diff_lam, diff_lam) / (rho + 1e-12)) + \
#                (rho * jnp.dot(diff_y, diff_y))
#     else:
#         raise ValueError("loss_type must be 'bal' or 'sum' or 'lyap'.")


# def one_step_loss(rho_scalar, frozen_state: ADMMState,
#                   A: jnp.ndarray, b: jnp.ndarray,
#                   loss_type: str, w_s: float, w_r: float,
#                   rho_clip: Tuple[float, float]):
#     """Loss after exactly ONE ADMM step at a given rho with a frozen state."""
#     next_state, (r, s) = admm_one_step(
#         frozen_state, jnp.clip(rho_scalar, *rho_clip), A, b
#     )
#     return step_loss_from_residuals(
#         r, s, loss_type, w_s, w_r,
#         rho=rho_scalar, y=next_state.y, lam=next_state.lam
#     )


# def fd_grad_rho(rho_scalar: jnp.ndarray, frozen_state: ADMMState,
#                 A: jnp.ndarray, b: jnp.ndarray,
#                 loss_type: str, w_s: float, w_r: float,
#                 rho_clip: Tuple[float, float],
#                 h_abs: float = 1e-4, h_rel: float = 1e-2) -> jnp.ndarray:
#     """Central-difference dL/drho with safe fallback if clipping collapses."""
#     h = jnp.maximum(h_abs, jnp.abs(rho_scalar) * h_rel)
#     rho_p = jnp.clip(rho_scalar + h, *rho_clip)
#     rho_m = jnp.clip(rho_scalar - h, *rho_clip)

#     # fallback to one-sided if both sides collapse
#     if float(rho_p) == float(rho_m):
#         Lp = one_step_loss(rho_p, frozen_state, A, b,
#                            loss_type, w_s, w_r, rho_clip)
#         L0 = one_step_loss(rho_scalar, frozen_state, A, b,
#                            loss_type, w_s, w_r, rho_clip)
#         return (Lp - L0) / jnp.maximum(h, 1e-12)

#     Lp = one_step_loss(rho_p, frozen_state, A, b,
#                        loss_type, w_s, w_r, rho_clip)
#     Lm = one_step_loss(rho_m, frozen_state, A, b,
#                        loss_type, w_s, w_r, rho_clip)
#     return (Lp - Lm) / jnp.maximum(rho_p - rho_m, 1e-12)


# def fd_grad_nu(nu_scalar: jnp.ndarray, frozen_state: ADMMState,
#                A: jnp.ndarray, b: jnp.ndarray,
#                loss_type: str, w_s: float, w_r: float,
#                rho_clip: Tuple[float, float], nu_clip: Tuple[float, float], r_norm: float, s_norm: float,
#                h_nu: float = 1e-3) -> jnp.ndarray:
#     """Central-difference dL/dnu where rho=exp(nu)."""
#     # DT = jnp.float64
#     # nu = jnp.asarray(nu_scalar, DT)
#     # nu_lo = jnp.asarray(nu_clip[0], DT)
#     # nu_hi = jnp.asarray(nu_clip[1], DT)
#     # rho_lo = jnp.asarray(rho_clip[0], DT)
#     # rho_hi = jnp.asarray(rho_clip[1], DT)
#     # h = jnp.asarray(h_nu, DT)
#     # # Propose central points in nu-space and clip
#     # nu_p = jnp.clip(nu + h, nu_lo, nu_hi)
#     # nu_m = jnp.clip(nu - h, nu_lo, nu_hi)

#     # # Map to rho and clip in rho-space as well (safety)
#     # rho_p = jnp.clip(jnp.exp(nu_p), rho_lo, rho_hi)
#     # rho_m = jnp.clip(jnp.exp(nu_m), rho_lo, rho_hi)
#     # rho_0 = jnp.clip(jnp.exp(nu),   rho_lo, rho_hi)

#     # # Evaluate one-step loss at endpoints
#     # Lp = one_step_loss(rho_p, frozen_state, A, b,
#     #                    loss_type, w_s, w_r, rho_clip)
#     # Lm = one_step_loss(rho_m, frozen_state, A, b,
#     #                    loss_type, w_s, w_r, rho_clip)

#     # # Central difference denominator using the *actual* separation (handles clipping)
#     # den_c = jnp.maximum(nu_p - nu_m, jnp.asarray(1e-12, DT))
#     # g_c = (Lp - Lm) / den_c

#     # # If both sides collapse (very tight bounds), fall back to one-sided from interior
#     # both_collapsed = (nu_p == nu_m)
#     # L0 = one_step_loss(rho_0, frozen_state, A, b,
#     #                    loss_type, w_s, w_r, rho_clip)
#     # den_f = jnp.maximum(nu_p - nu, jnp.asarray(1e-12, DT))
#     # den_b = jnp.maximum(nu - nu_m, jnp.asarray(1e-12, DT))
#     # g_f = (Lp - L0) / den_f     # forward
#     # g_b = (L0 - Lm) / den_b     # backward

#     # # Prefer central; if collapsed, choose the smaller-magnitude one-sided
#     # gval = jnp.where(
#     #     both_collapsed,
#     #     jnp.where(jnp.abs(g_f) < jnp.abs(g_b), g_f, g_b),
#     #     g_c
#     # )

#     # if loss_type == "sum":
#     #     r2 = jnp.asarray(r_norm, DT)**2
#     #     s2 = jnp.asarray(s_norm, DT)**2
#     #     g_an = 2.0 * (w_s * s2 - w_r * r2) / (w_s * s2 + w_r * r2 + 1e-12)
#     #     # limit magnitude to 2.0 but keep gval sign aligned with g_an
#     #     gval = jnp.sign(g_an) * jnp.minimum(jnp.abs(gval),
#     #                                         jnp.asarray(2.0, DT))

#     # return gval
#     nu_p = jnp.clip(nu_scalar + h_nu, *nu_clip)
#     nu_m = jnp.clip(nu_scalar - h_nu, *nu_clip)
#     rho_p = jnp.clip(jnp.exp(nu_p), *rho_clip)
#     rho_m = jnp.clip(jnp.exp(nu_m), *rho_clip)
#     # fallback to one-sided if both sides collapse
#     if float(rho_p) == float(rho_m):
#         Lp = one_step_loss(rho_p, frozen_state, A, b,
#                            loss_type, w_s, w_r, rho_clip)
#         L0 = one_step_loss(jnp.clip(jnp.exp(nu_scalar), *rho_clip),
#                            frozen_state, A, b, loss_type, w_s, w_r, rho_clip)
#         return (Lp - L0) / jnp.maximum(h_nu, 1e-12)

#     Lp = one_step_loss(rho_p, frozen_state, A, b,
#                        loss_type, w_s, w_r, rho_clip)
#     Lm = one_step_loss(rho_m, frozen_state, A, b,
#                        loss_type, w_s, w_r, rho_clip)
#     return (Lp - Lm) / jnp.maximum(nu_p - nu_m, 1e-12)
# # --- Boyd stopping thresholds for r and s ---


# def admm_epsilons(x: jnp.ndarray, y: jnp.ndarray, u: jnp.ndarray,
#                   eps_abs=1e-4, eps_rel=1e-3):
#     """
#     For constraint x - y = 0 and unscaled dual λ, the usual epsilons reduce to:
#       eps_pri = sqrt(n)*eps_abs + eps_rel * max(||x||, ||y||, 1)
#       eps_dua = sqrt(n)*eps_abs + eps_rel * ||λ||
#     """
#     # n = x.shape[0]
#     # nrt = jnp.sqrt(n)
#     # max_term = jnp.maximum(jnp.maximum(safe_norm(x), safe_norm(y)), 1.0)
#     # eps_pri = nrt * eps_abs + eps_rel * max_term
#     # eps_dua = nrt * eps_abs + eps_rel * \
#     #     safe_norm(u)  # using λ for scaling term here
#     DT = jnp.float64
#     x = x.astype(DT)
#     y = y.astype(DT)
#     u = u.astype(DT)
#     eps_abs = jnp.asarray(eps_abs, DT)
#     eps_rel = jnp.asarray(eps_rel, DT)

#     n = x.shape[0]
#     nrt = jnp.sqrt(jnp.asarray(n, DT))

#     nx = jnp.linalg.norm(x)
#     ny = jnp.linalg.norm(y)
#     nlam = jnp.linalg.norm(u)

#     max_term = jnp.maximum(jnp.maximum(nx, ny), jnp.asarray(1.0, DT))

#     eps_pri = nrt * eps_abs + eps_rel * max_term
#     eps_dua = nrt * eps_abs + eps_rel * nlam
#     return eps_pri, eps_dua

# # --- TRUE ONLINE driver ---


# def online_admm(
#     A: jnp.ndarray,
#     b: jnp.ndarray,
#     max_it: int = 2000,
#     rho0: float = 1.0,
#     eta: float = 1e-2,
#     online: bool = True,
#     online_type: str = "exact_grad",  # "exact_grad" or "finite_diff"
#     loss_type: str = "bal",  # "bal" or "sum" or "lyap"
#     w_s: float = 1.0, w_r: float = 1.0,
#     param: str = "nu",         # "rho" or "nu" (nu = log rho)
#     rho_clip: Tuple[float, float] = (1e-6, 1e6),
#     gclip: float = 1e3,
#     nu_clip: Tuple[float, float] = (-30.0, 30.0),
#     eps_abs: float = 1e-4, eps_rel: float = 1e-3,
# ):
#     """
#     Interleaves ADMM steps and rho updates. At each iteration k:
#       (state_{k+1}, r_k, s_k) = ADMM_step(state_k; rho_k)
#       dL_k/d rho = grad wrt rho of step loss with state_k frozen
#       update rho_k -> rho_{k+1}
#       check stopping on r_k, s_k (Boyd)
#     """
#     m, n = A.shape
#     z = jnp.zeros(n, dtype=A.dtype)
#     state = ADMMState(z, z, z, z)

#     rho = jnp.asarray(rho0, dtype=A.dtype)
#     nu = jnp.log(rho)

#     # grad of "one-step loss wrt rho" with the current state frozen
#     def one_step_loss(rho_scalar, frozen_state: ADMMState):
#         # run exactly ONE ADMM step with that rho and given frozen state
#         next_state, (r, s) = admm_one_step(
#             frozen_state, jnp.clip(rho_scalar, *rho_clip), A, b)
#         return step_loss_from_residuals(r, s, loss_type, w_s, w_r, rho=rho_scalar,
#                                         y=next_state.y, lam=next_state.lam)

#     grad_one_step_loss = jax.grad(one_step_loss)

#     rho_hist = []
#     loss_hist = []
#     r_hist = []
#     s_hist = []
#     obj = []
#     # inside online_admm, before the loop
#     obj_fg = []   # NEW: f(x)+g(z) per iteration
#     eps_pri_hist = []
#     eps_dua_hist = []

#     for k in trange(max_it, desc=f"Online ADMM, loss={loss_type}, online={online}, type={online_type}, param={param}"):
#         # Take one ADMM step (forward)
#         state_next, (r_k, s_k) = admm_one_step(
#             state, jnp.clip(rho, *rho_clip), A, b)
#         L_k = one_step_loss(rho, state)  # step loss at this step

#         if online:
#             if online_type == "exact_grad":
#                 # Compute per-step loss and autodiff grad wrt rho using the *previous* state
#                 dL_drho = grad_one_step_loss(rho, state)  # gradient

#                 # Clip gradient to be safe
#                 dL_drho = jnp.clip(dL_drho, -gclip, gclip)

#                 # Update rho
#                 if param == "rho":
#                     rho = jnp.clip(rho - eta * dL_drho, *rho_clip)
#                 else:  # scaled form
#                     dL_dnu = rho * dL_drho
#                     dL_dnu = jnp.clip(dL_dnu, -gclip, gclip)
#                     nu = jnp.clip(nu - eta * dL_dnu, *nu_clip)
#                     rho = jnp.clip(jnp.exp(nu), *rho_clip)
#             elif online_type == "finite_diff":  # finite difference
#                 if param == "rho":
#                     dL_drho = fd_grad_rho(
#                         rho, state, A, b, loss_type, w_s, w_r, rho_clip)
#                     # print(f"dL_drho (FD): {dL_drho}")
#                     dL_drho = jnp.clip(dL_drho, -gclip, gclip)
#                     rho = jnp.clip(rho - eta * dL_drho, *rho_clip)
#                     nu = jnp.clip(jnp.log(rho), *nu_clip)  # keep in sync
#                 else:  # param == "nu"
#                     dL_dnu = fd_grad_nu(
#                         nu, state, A, b, loss_type, w_s, w_r,
#                         rho_clip, nu_clip,
#                         # prefer plain norm for guards
#                         r_norm=jnp.linalg.norm(r_k),
#                         s_norm=jnp.linalg.norm(s_k),
#                         # h_nu=0.05
#                     )
#                     dL_dnu = jnp.clip(dL_dnu, -gclip, gclip)
#                     nu = jnp.clip(nu - eta * dL_dnu, *nu_clip)
#                     rho = jnp.clip(jnp.exp(nu), *rho_clip)
#             else:
#                 raise ValueError(
#                     "online_type must be 'exact_grad' or 'finite_diff'")

#         # print(f"Iteration {k}: rho={rho}, step loss={L_k}")
#         # Log & stopping
#         rho_hist.append(float(rho))
#         loss_hist.append(float(L_k))
#         r_norm = float(safe_norm(r_k))
#         s_norm = float(safe_norm(s_k))
#         r_hist.append(r_norm)
#         s_hist.append(s_norm)
#         obj.append(float(0.5 * jnp.sum((A @ state_next.x - b)**2)))
#         f_val = 0.5 * jnp.sum((A @ state_next.x - b) ** 2)
#         g_val = jnp.where(safe_norm(state_next.y) <= 1.0 + 1e-12, 0.0, jnp.inf)
#         obj_fg.append(float(f_val + g_val))

#         eps_pri, eps_dua = admm_epsilons(state_next.x, state_next.y, state_next.lam,
#                                          eps_abs=eps_abs, eps_rel=eps_rel)
#         eps_pri_hist.append(float(eps_pri))
#         eps_dua_hist.append(float(eps_dua))
#         if (r_norm <= float(eps_pri)) and (s_norm <= float(eps_dua)):
#             state = state_next
#             break

#         # step state forward
#         state = state_next

#     logs = {
#         "rho_hist": jnp.array(rho_hist),
#         "loss_hist": jnp.array(loss_hist),
#         "r_norm_hist": jnp.array(r_hist),
#         "s_norm_hist": jnp.array(s_hist),
#         "iters": len(rho_hist),
#         "obj": jnp.array(obj),
#         "obj_fg": jnp.array(obj_fg),  # NEW: f(x)+g(z) per iteration
#         "eps_pri_hist": jnp.array(eps_pri_hist),
#         "eps_dua_hist": jnp.array(eps_dua_hist)
#     }
#     return state, rho, logs


# def generate_synthetic_data(key, m, n, noise_level=0.05, seed=0):
#     A = jax.random.normal(key, (m, n)) / jnp.sqrt(m)
#     x_true = jax.random.normal(key, (n,))
#     x_true = x_true / (safe_norm(x_true))
#     b = A @ x_true + noise_level * jax.random.normal(key, (m,))
#     return A, b, x_true


# # # -------- quick usage example --------
# # if __name__ == "__main__":
# #     key = jax.random.key(0)
# #     m, n = 80, 50

# #     methods = [
# #         # ("bal", True, "exact_grad", "rho"),
# #         ("bal", True, "exact_grad", "nu"),
# #         # ("sum", True, "exact_grad", "rho"),
# #         ("sum", True, "exact_grad", "nu"),
# #         # ("lyap", True, "exact_grad", "rho"),
# #         ("lyap", True, "exact_grad", "nu"),
# #         # ("bal", True, "finite_diff", "rho"),
# #         ("bal", True, "finite_diff", "nu"),
# #         # ("sum", True, "finite_diff", "rho"),
# #         ("sum", True, "finite_diff", "nu"),
# #         # ("lyap", True, "finite_diff", "rho"),
# #         ("lyap", True, "finite_diff", "nu"),
# #         ("bal", False, "exact_grad", "rho")]

# #     num_trials = 5
# #     rho_hist = {m: [] for m in methods}
# #     constraint_violation = {m: [] for m in methods}
# #     obj = {m: [] for m in methods}
# #     iters_taken = {m: [] for m in methods}
# #     objective_hist_fg = {m: [] for m in methods}

# #     for trial in range(num_trials):
# #         seed = trial
# #         key = jax.random.key(seed)
# #         key, subkey = jax.random.split(key)
# #         A, b, x_true = generate_synthetic_data(subkey, m, n, noise_level=0.05)
# #         print(f"\n=== Trial {trial+1}/{num_trials} ===")

# #         summary_path = f"{root_dir}/summary_{trial}.txt"
# #         with open(summary_path, "w") as f:
# #             for loss_type, online, online_type, param in methods:
# #                 print(
# #                     f"\n=== Running online ADMM with loss_type={loss_type}, online={online}, online_type={online_type}, param={param} ===")
# #                 state, rho_final, logs = online_admm(
# #                     A, b, max_it=1000, rho0=1.0, eta=5e-2,
# #                     loss_type=loss_type, param=param, online=online, online_type=online_type, eps_abs=1e-4, eps_rel=1e-3
# #                 )
# #                 # f.write(
# #                 #     f"=== Summary for loss_type={loss_type}, online={online}, online_type={online_type}, param={param} ===\n")
# #                 # f.write(f"final obj: {float(logs['obj'][-1])}\n")
# #                 # f.write(f"final rho: {float(rho_final)}\n")
# #                 # f.write(f"iters: {logs['iters']}\n")
# #                 # f.write(
# #                 #     f"last ||r||, ||s||: {float(logs['r_norm_hist'][-1])}, {float(logs['s_norm_hist'][-1])}\n\n")

# #                 rho_hist[(loss_type, online, online_type, param)
# #                          ].append(logs["rho_hist"])
# #                 constraint_violation[(loss_type, online, online_type, param)].append(
# #                     logs["r_norm_hist"])
# #                 obj[(loss_type, online, online_type, param)].append(logs["obj"])
# #                 iters_taken[(loss_type, online, online_type, param)
# #                             ].append(int(logs["iters"]))
# #                 objective_hist_fg[(loss_type, online, online_type, param)].append(
# #                     logs["obj_fg"])

# #         print(
# #             f"\nSummary of all runs in trial {trial} saved to {summary_path}")
# #         print(
# #             f"All plots saved to {root_dir}/loss_<type>_param_<type>/ directories.")

# #     # === AFTER all trials have completed ===
# #     # Boxplots of FINAL values across trials
# #     finals_c, finals_o = aggregate_final_metrics(constraint_violation, obj)

# #     # Optional: choose an ordering of methods (e.g., group by loss, param)
# #     ordered_methods = sorted(finals_c.keys(), key=lambda k: (
# #         k[0], k[2], k[3], k[1]))  # (loss, online_type, param, online)

# #     plots_dir = os.path.join(root_dir, "aggregate_plots")
# #     ensure_dir(plots_dir)

# #     plots_dir = os.path.join(root_dir, "aggregate_plots")
# #     plot_cv_obj_twin_per_method(
# #         constraint_violation,
# #         objective_hist_fg,                         # f(x)+g(z)
# #         outdir=os.path.join(plots_dir, "cv_obj_twin"),
# #         ylog_cv=True,
# #         ylog_obj=False,       # flip to True if you want objective on log-scale too
# #         show_mean_band=True,
# #         alpha_runs=0.25
# #     )

# #     # Box plot of iterations to finish across trials
# #     ordered_methods = sorted(iters_taken.keys(), key=lambda k: (
# #         k[0], k[2], k[3], k[1]))  # (loss, online_type, param, online)
# #     plot_iters_boxplot(
# #         iters_taken,
# #         outpath=os.path.join(plots_dir, "boxplot_iterations.png"),
# #         order_keys=ordered_methods
# #     )
# #     # ρ trajectories: single grand figure with all methods (overlay),
# #     # plus one figure per method with all runs + mean±std
# #     plot_rho_trajectories_all(
# #         rho_hist,
# #         title=r"ρ Trajectories Across Methods (mean ± std shaded)",
# #         outpath=os.path.join(plots_dir, "rho_trajectories_all.png"),
# #         y_log=True,
# #         show_mean_band=True,
# #         alpha_runs=0.25
# #     )

# #     plot_rho_trajectories_per_method(
# #         rho_hist,
# #         outdir=os.path.join(plots_dir, "rho_trajectories_by_method"),
# #         y_log=True
# #     )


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
root_dir = "exact_gradient_results"
os.makedirs(root_dir, exist_ok=True)


def safe_norm(x):
    eps = 1e-12 if x.dtype == jnp.float64 else 1e-6
    return jnp.sqrt(jnp.sum(x * x) + eps)


def proj_unit_ball(v):
    nrm = safe_norm(v)
    return lax.cond(nrm <= 1.0,
                    lambda _: v,
                    lambda _: v / nrm,
                    operand=None)

# --- ADMM state ---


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

# --- step loss (balanced / sum) from residuals ---


def step_loss_from_residuals(
    r: jnp.ndarray,
    s: jnp.ndarray,
    loss_type: str,
    w_s: float,
    w_r: float,
    *,
    rho: jnp.ndarray | None = None,
    y: jnp.ndarray | None = None,
    lam: jnp.ndarray | None = None,
    y_star: jnp.ndarray | None = None,
    lam_star: jnp.ndarray | None = None,
) -> jnp.ndarray:
    R = safe_norm(r)
    S = safe_norm(s)
    if loss_type == "bal":
        # (log||s|| - log||r||)^2
        return (jnp.log(S) - jnp.log(R))**2
    elif loss_type == "sum":
        # log(w_s ||s||^2 + w_r ||r||^2)
        return jnp.log(w_s * (S**2) + w_r * (R**2))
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
                  loss_type: str, w_s: float, w_r: float,
                  rho_clip: Tuple[float, float]):
    """Loss after exactly ONE ADMM step at a given rho with a frozen state."""
    next_state, (r, s) = admm_one_step(
        frozen_state, jnp.clip(rho_scalar, *rho_clip), A, b
    )
    return step_loss_from_residuals(
        r, s, loss_type, w_s, w_r,
        rho=rho_scalar, y=next_state.y, lam=next_state.lam
    )


def fd_grad_rho(rho_scalar: jnp.ndarray, frozen_state: ADMMState,
                A: jnp.ndarray, b: jnp.ndarray,
                loss_type: str, w_s: float, w_r: float,
                rho_clip: Tuple[float, float],
                h_abs: float = 1e-4, h_rel: float = 1e-2) -> jnp.ndarray:
    """Central-difference dL/drho with safe fallback if clipping collapses."""
    h = jnp.maximum(h_abs, jnp.abs(rho_scalar) * h_rel)
    rho_p = jnp.clip(rho_scalar + h, *rho_clip)
    rho_m = jnp.clip(rho_scalar - h, *rho_clip)

    # fallback to one-sided if both sides collapse
    if float(rho_p) == float(rho_m):
        Lp = one_step_loss(rho_p, frozen_state, A, b,
                           loss_type, w_s, w_r, rho_clip)
        L0 = one_step_loss(rho_scalar, frozen_state, A, b,
                           loss_type, w_s, w_r, rho_clip)
        return (Lp - L0) / jnp.maximum(h, 1e-12)

    Lp = one_step_loss(rho_p, frozen_state, A, b,
                       loss_type, w_s, w_r, rho_clip)
    Lm = one_step_loss(rho_m, frozen_state, A, b,
                       loss_type, w_s, w_r, rho_clip)
    return (Lp - Lm) / jnp.maximum(rho_p - rho_m, 1e-12)


def fd_grad_nu(nu_scalar: jnp.ndarray, frozen_state: ADMMState,
               A: jnp.ndarray, b: jnp.ndarray,
               loss_type: str, w_s: float, w_r: float,
               rho_clip: Tuple[float, float], nu_clip: Tuple[float, float],
               h_nu: float = 1e-3) -> jnp.ndarray:
    """Central-difference dL/dnu where rho=exp(nu)."""
    nu_p = jnp.clip(nu_scalar + h_nu, *nu_clip)
    nu_m = jnp.clip(nu_scalar - h_nu, *nu_clip)
    rho_p = jnp.clip(jnp.exp(nu_p), *rho_clip)
    rho_m = jnp.clip(jnp.exp(nu_m), *rho_clip)

    # fallback to one-sided if both sides collapse
    if float(rho_p) == float(rho_m):
        Lp = one_step_loss(rho_p, frozen_state, A, b,
                           loss_type, w_s, w_r, rho_clip)
        L0 = one_step_loss(jnp.clip(jnp.exp(nu_scalar), *rho_clip),
                           frozen_state, A, b, loss_type, w_s, w_r, rho_clip)
        return (Lp - L0) / jnp.maximum(h_nu, 1e-12)

    Lp = one_step_loss(rho_p, frozen_state, A, b,
                       loss_type, w_s, w_r, rho_clip)
    Lm = one_step_loss(rho_m, frozen_state, A, b,
                       loss_type, w_s, w_r, rho_clip)
    return (Lp - Lm) / jnp.maximum(nu_p - nu_m, 1e-12)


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
    max_term = jnp.maximum(jnp.maximum(safe_norm(x), safe_norm(y)), 1.0)
    eps_pri = nrt * eps_abs + eps_rel * max_term
    eps_dua = nrt * eps_abs + eps_rel * \
        safe_norm(u)  # using λ for scaling term here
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
    rho_clip: Tuple[float, float] = (1e-6, 1e6),
    gclip: float = 1e3,
    nu_clip: Tuple[float, float] = (-30.0, 30.0),
    eps_abs: float = 1e-4, eps_rel: float = 1e-3,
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

    # grad of "one-step loss wrt rho" with the current state frozen
    def one_step_loss(rho_scalar, frozen_state: ADMMState):
        # run exactly ONE ADMM step with that rho and given frozen state
        next_state, (r, s) = admm_one_step(
            frozen_state, jnp.clip(rho_scalar, *rho_clip), A, b)
        return step_loss_from_residuals(r, s, loss_type, w_s, w_r, rho=rho_scalar,
                                        y=next_state.y, lam=next_state.lam)

    grad_one_step_loss = jax.grad(one_step_loss)

    rho_hist = []
    loss_hist = []
    r_hist = []
    s_hist = []
    obj = []
    # inside online_admm, before the loop
    obj_fg = []   # NEW: f(x)+g(z) per iteration
    eps_pri_hist = []
    eps_dua_hist = []

    for k in trange(max_it, desc=f"Online ADMM, loss={loss_type}, online={online}, type={online_type}, param={param}"):
        # Take one ADMM step (forward)
        state_next, (r_k, s_k) = admm_one_step(
            state, jnp.clip(rho, *rho_clip), A, b)
        L_k = one_step_loss(rho, state)  # step loss at this step

        if online:
            if online_type == "exact_grad":
                # Compute per-step loss and autodiff grad wrt rho using the *previous* state
                dL_drho = grad_one_step_loss(rho, state)  # gradient

                # Clip gradient to be safe
                dL_drho = jnp.clip(dL_drho, -gclip, gclip)

                # Update rho
                if param == "rho":
                    rho = jnp.clip(rho - eta * dL_drho, *rho_clip)
                else:  # scaled form
                    dL_dnu = rho * dL_drho
                    dL_dnu = jnp.clip(dL_dnu, -gclip, gclip)
                    nu = jnp.clip(nu - eta * dL_dnu, *nu_clip)
                    rho = jnp.clip(jnp.exp(nu), *rho_clip)
            elif online_type == "finite_diff":  # finite difference
                if param == "rho":
                    dL_drho = fd_grad_rho(
                        rho, state, A, b, loss_type, w_s, w_r, rho_clip)
                    dL_drho = jnp.clip(dL_drho, -gclip, gclip)
                    rho = jnp.clip(rho - eta * dL_drho, *rho_clip)
                    nu = jnp.clip(jnp.log(rho), *nu_clip)  # keep in sync
                else:  # param == "nu"
                    dL_dnu = fd_grad_nu(
                        nu, state, A, b, loss_type, w_s, w_r, rho_clip, nu_clip)
                    dL_dnu = jnp.clip(dL_dnu, -gclip, gclip)
                    nu = jnp.clip(nu - eta * dL_dnu, *nu_clip)
                    rho = jnp.clip(jnp.exp(nu), *rho_clip)
            else:
                raise ValueError(
                    "online_type must be 'exact_grad' or 'finite_diff'")

        # Log & stopping
        rho_hist.append(float(rho))
        loss_hist.append(float(L_k))
        r_norm = float(safe_norm(r_k))
        s_norm = float(safe_norm(s_k))
        r_hist.append(r_norm)
        s_hist.append(s_norm)
        obj.append(float(0.5 * jnp.sum((A @ state_next.x - b)**2)))
        f_val = 0.5 * jnp.sum((A @ state_next.x - b) ** 2)
        g_val = jnp.where(safe_norm(state_next.y) <= 1.0 + 1e-12, 0.0, jnp.inf)
        obj_fg.append(float(f_val + g_val))

        eps_pri, eps_dua = admm_epsilons(state_next.x, state_next.y, state_next.lam,
                                         eps_abs=eps_abs, eps_rel=eps_rel)
        eps_pri_hist.append(float(eps_pri))
        eps_dua_hist.append(float(eps_dua))
        if (r_norm <= float(eps_pri)) and (s_norm <= float(eps_dua)):
            state = state_next
            break

        # step state forward
        state = state_next

    logs = {
        "rho_hist": jnp.array(rho_hist),
        "loss_hist": jnp.array(loss_hist),
        "r_norm_hist": jnp.array(r_hist),
        "s_norm_hist": jnp.array(s_hist),
        "iters": len(rho_hist),
        "obj": jnp.array(obj),
        "obj_fg": jnp.array(obj_fg),  # NEW: f(x)+g(z) per iteration
        "eps_pri_hist": jnp.array(eps_pri_hist),
        "eps_dua_hist": jnp.array(eps_dua_hist)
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
    x_true = jnp.zeros((n,))
    vals = jax.random.normal(key_vals, (support.shape[0],))
    x_true = x_true.at[support].set(vals)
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
    key = jax.random.key(0)
    m, n = 80, 50

    methods = [
        # ("bal", True, "exact_grad", "rho"),
        ("bal", True, "exact_grad", "nu"),
        # ("sum", True, "exact_grad", "rho"),
        ("sum", True, "exact_grad", "nu"),
        # ("lyap", True, "exact_grad", "rho"),
        ("lyap", True, "exact_grad", "nu"),
        # ("bal", True, "finite_diff", "rho"),
        ("bal", True, "finite_diff", "nu"),
        # ("sum", True, "finite_diff", "rho"),
        ("sum", True, "finite_diff", "nu"),
        # ("lyap", True, "finite_diff", "rho"),
        ("lyap", True, "finite_diff", "nu"),
        ("bal", False, "exact_grad", "rho")]

    num_trials = 5
    rho_hist = {m: [] for m in methods}
    constraint_violation = {m: [] for m in methods}
    obj = {m: [] for m in methods}
    iters_taken = {m: [] for m in methods}
    objective_hist_fg = {m: [] for m in methods}

    for trial in range(num_trials):
        seed = trial
        key = jax.random.key(seed)
        key, subkey = jax.random.split(key)
        A, b, x_true = generate_synthetic_data(subkey, m, n, noise_level=0.05)
        print(f"\n=== Trial {trial+1}/{num_trials} ===")

        summary_path = f"{root_dir}/summary_{trial}.txt"
        with open(summary_path, "w") as f:
            for loss_type, online, online_type, param in methods:
                print(
                    f"\n=== Running online ADMM with loss_type={loss_type}, online={online}, online_type={online_type}, param={param} ===")
                state, rho_final, logs = online_admm(
                    A, b, max_it=1000, rho0=1.0, eta=5e-2,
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
            f"All plots saved to {root_dir}/loss_<type>_param_<type>/ directories.")

    # === AFTER all trials have completed ===
    # Boxplots of FINAL values across trials
    finals_c, finals_o = aggregate_final_metrics(constraint_violation, obj)

    # Optional: choose an ordering of methods (e.g., group by loss, param)
    ordered_methods = sorted(finals_c.keys(), key=lambda k: (
        k[0], k[2], k[3], k[1]))  # (loss, online_type, param, online)

    plots_dir = os.path.join(root_dir, "aggregate_plots")
    ensure_dir(plots_dir)

    plots_dir = os.path.join(root_dir, "aggregate_plots")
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
    ordered_methods = sorted(iters_taken.keys(), key=lambda k: (
        k[0], k[2], k[3], k[1]))  # (loss, online_type, param, online)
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
