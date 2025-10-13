# admm_svm_jax_all.py
from __future__ import annotations
from collections import defaultdict, OrderedDict
import datetime as dt
import pickle
import csv
import json
import os
from collections import OrderedDict
import numpy as np
from typing import Tuple, Optional
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from tqdm import trange

# Optional: enable float64 like NumPy
# from jax.config import config
# config.update("jax_enable_x64", True)

# -------- Loss on (||r||, ||s||) --------


def _compute_loss_from_norms_jax(r_norm, s_norm, loss_type, w_r, w_s, clip_res):
    r = jnp.clip(jnp.asarray(r_norm), clip_res[0], clip_res[1])
    s = jnp.clip(jnp.asarray(s_norm), clip_res[0], clip_res[1])
    if loss_type == "balance":
        return (jnp.log(s) - jnp.log(r)) ** 2
    elif loss_type == "sum":
        return jnp.log(w_s * (s**2) + w_r * (r**2) + 1e-12)
    else:
        raise ValueError("loss_type must be 'balance' or 'sum'")

# -------- Analytic proxy gradient (your formulas) --------


def analytic_proxy_grad_from_norms(r_norm, s_norm, loss_type="balance", w_r=1.0, w_s=1.0, clip_res=(1e-12, 1e12)):
    r = jnp.clip(jnp.asarray(r_norm), clip_res[0], clip_res[1])
    s = jnp.clip(jnp.asarray(s_norm), clip_res[0], clip_res[1])
    if loss_type == "balance":
        return 2.0 * (jnp.log(s) - jnp.log(r))
    elif loss_type == "sum":
        num = w_s*(s**2) - w_r*(r**2)
        den = w_s*(s**2) + w_r*(r**2) + 1e-12
        return 2.0 * (num/den)
    else:
        raise ValueError("loss_type must be 'balance' or 'sum'")

# -------- Hinge prox --------


def _hinge_prox_piecewise(v, lam):
    m1 = (v <= 0.0)
    m3 = (v >= lam)
    out = jnp.zeros_like(v)
    out = jnp.where(m1, v, out)
    out = jnp.where(m3, v - lam, out)
    return out

# -------- One ADMM step (JIT & differentiable) --------


def make_one_step(X: jnp.ndarray, y_cls: jnp.ndarray, C: float, abs_tol: float, rel_tol: float):
    n, d = X.shape
    e = jnp.ones((n,), dtype=X.dtype)
    XTX = X.T @ X
    Xe = X.T @ e
    n1 = jnp.asarray(float(n), dtype=X.dtype)

    @jax.jit
    def one_step(w_in, b_in, z_in, u_in, rho_in):
        q = z_in - 1.0 + u_in
        yq = y_cls * q

        rhs_top = - (X.T @ yq)
        rhs_bot = - jnp.sum(y_cls * q)

        eye = jnp.eye(d, dtype=X.dtype)
        K11 = XTX + (1.0 / rho_in) * eye
        K12 = Xe
        K21 = Xe.T
        K22 = n1

        K = jnp.zeros((d + 1, d + 1), dtype=X.dtype)
        K = K.at[:d, :d].set(K11)
        K = K.at[:d, d].set(K12)
        K = K.at[d, :d].set(K21)
        K = K.at[d, d].set(K22)

        rhs = jnp.concatenate([rhs_top, rhs_bot[None]], axis=0)
        sol = jnp.linalg.solve(K, rhs)
        w_new = sol[:d]
        b_new = sol[d]

        Ax = y_cls * (X @ w_new + b_new)
        v = 1.0 - Ax - u_in
        lam = C / rho_in
        z_new = _hinge_prox_piecewise(v, lam)

        r_vec = Ax + z_new - 1.0
        u_new = u_in + r_vec

        zd = (z_new - z_in)
        s_w = rho_in * (X.T @ (y_cls * zd))
        s_b = rho_in * jnp.sum(y_cls * zd)
        s_vec = jnp.concatenate([s_w, s_b[None]], axis=0)

        r_norm = jnp.linalg.norm(r_vec)
        s_norm = jnp.linalg.norm(s_vec)

        margins = y_cls * (X @ w_new + b_new)
        hinge = jnp.maximum(0.0, 1.0 - margins)
        obj = 0.5 * (w_new @ w_new) + C * jnp.sum(hinge)

        f_val = 0.5 * (w_new @ w_new)
        g_val = C * jnp.sum(jnp.maximum(0.0, z_new))
        obj_fg = f_val + g_val

        pred = jnp.sign(X @ w_new + b_new)
        acc = jnp.mean((pred == y_cls).astype(X.dtype))

        Ax_norm = jnp.linalg.norm(Ax)
        z_norm = jnp.linalg.norm(z_new)
        c_norm = jnp.sqrt(n1)
        eps_pri = jnp.sqrt(n1) * abs_tol + rel_tol * \
            jnp.max(jnp.array([Ax_norm, z_norm, c_norm]))
        Atu = jnp.concatenate(
            [X.T @ (y_cls * u_new), jnp.array([jnp.sum(y_cls * u_new)])])
        eps_dua = jnp.sqrt(d + 1.0) * abs_tol + rel_tol * jnp.linalg.norm(Atu)

        return (w_new, b_new, z_new, u_new,
                r_norm, s_norm, obj, acc,
                eps_pri, eps_dua, obj_fg)

    return one_step

# -------- Differentiable rollout loss over fd_steps --------


def make_rollout_loss(step_once, X, y_cls, loss_type, w_r, w_s, clip_res, fd_steps: int):
    @jax.jit
    def rollout_loss(ulog, w0, b0, z0, u0, rho0):
        rho_trial = jnp.exp(ulog)
        u_trial = (rho0 * u0) / rho_trial  # keep y = rho*u invariant

        def body(carry, _):
            w_c, b_c, z_c, u_c = carry
            (w_n, b_n, z_n, u_n,
             r_n, s_n, _obj, _acc, _ep, _ed, _ofg) = step_once(w_c, b_c, z_c, u_c, rho_trial)
            return (w_n, b_n, z_n, u_n), (r_n, s_n)

        (w_f, b_f, z_f, u_f), (r_hist, s_hist) = jax.lax.scan(
            body, (w0, b0, z0, u_trial), xs=None, length=fd_steps
        )
        rN, sN = r_hist[-1], s_hist[-1]
        return _compute_loss_from_norms_jax(rN, sN, loss_type, w_r, w_s, clip_res)

    return rollout_loss

# -------- Central-difference gradient wrt log-ρ (diagnostic/option) --------


def fd_grad_dulog(rollout_loss_fun, ulog, w, b, z, u, rho, eps: float):
    Lm = rollout_loss_fun(ulog - eps, w, b, z, u, rho)
    Lp = rollout_loss_fun(ulog + eps, w, b, z, u, rho)
    return float((Lp - Lm) / (2.0 * eps)), float(Lp)

# =======================
# Main solver with modes
# =======================


def admm_svm_jax_all(
    X, y_cls,
    C: float = 1.0,
    rho0: float = 1.0,
    max_iter: int = 500,
    abs_tol: float = 1e-3,
    rel_tol: float = 1e-2,
    online: bool = True,
    loss_type: str = "balance",          # "balance" | "sum"
    # "exact" | "analytic" | "finite_diff" | "blend"
    update_rule: str = "exact",
    alpha: float = 0.25,                 # step size in log-ρ
    w_r: float = 1.0,
    w_s: float = 1.0,
    rho_bounds: Tuple[float, float] = (1e-4, 1e4),
    clip_res: Tuple[float, float] = (1e-12, 1e12),
    fd_steps: int = 1,                   # rollout length used by "exact" and "finite_diff"
    # central difference step (log-ρ) for "finite_diff"
    fd_eps: float = 1e-4,
    blend_beta: float = 0.5,             # weight on analytic in "blend" (0..1)
    # mimic NumPy: force FD sign to match analytic on "sum"
    sign_guard_sum: bool = True,
    trust_gamma: float = 1.5,            # cap Δlogρ to ±log(gamma)
    gclip: Optional[float] = None,       # optional clip on gradient magnitude
    return_history: bool = True,
    verbose: bool = False,
    seed: Optional[int] = None,
):
    X = jnp.asarray(X)
    y_cls = jnp.asarray(y_cls).reshape(-1)
    assert set(jnp.unique(y_cls).tolist()).issubset({-1.0, 1.0})

    step_once = make_one_step(X, y_cls, C, abs_tol, rel_tol)
    rollout_loss = make_rollout_loss(
        step_once, X, y_cls, loss_type, w_r, w_s, clip_res, fd_steps)

    # vars
    n, d = X.shape
    w = jnp.zeros((d,), dtype=X.dtype)
    b = jnp.asarray(0.0, dtype=X.dtype)
    z = jnp.zeros((n,), dtype=X.dtype)
    u = jnp.zeros((n,), dtype=X.dtype)
    rho = float(rho0)
    ulog = float(jnp.log(rho0))

    hist = dict(r=[], s=[], rho=[], obj=[], acc=[],
                eps_pri=[], eps_dua=[], obj_fg=[],
                g=[], L=[], L_trial=[])

    for k in range(max_iter):
        (w, b, z, u,
         r_norm, s_norm, obj, acc,
         eps_pri, eps_dua, obj_fg) = step_once(w, b, z, u, jnp.asarray(rho, dtype=X.dtype))

        if return_history:
            hist["r"].append(float(r_norm))
            hist["s"].append(float(s_norm))
            hist["rho"].append(float(rho))
            hist["obj"].append(float(obj))
            hist["acc"].append(float(acc))
            hist["eps_pri"].append(float(eps_pri))
            hist["eps_dua"].append(float(eps_dua))
            hist["obj_fg"].append(float(obj_fg))

        if (float(r_norm) <= float(eps_pri)) and (float(s_norm) <= float(eps_dua)):
            if verbose:
                print(f"Converged at k={k}")
            break

        if online:
            # current loss for logging
            L_now = float(_compute_loss_from_norms_jax(
                r_norm, s_norm, loss_type, w_r, w_s, clip_res))
            g_val = 0.0
            L_trial = float("nan")

            if update_rule == "exact":
                # exact gradient via autodiff through rollout
                rollout_loss_jit = jax.jit(rollout_loss)
                L_trial_jax, dL_dulog = jax.value_and_grad(rollout_loss_jit)(
                    jnp.asarray(ulog), w, b, z, u, jnp.asarray(rho)
                )
                g_val = float(dL_dulog)
                L_trial = float(L_trial_jax)

            elif update_rule == "analytic":
                g_val = float(analytic_proxy_grad_from_norms(
                    r_norm, s_norm, loss_type, w_r, w_s, clip_res))
                # keep L_trial as NaN (no rollout change)

            elif update_rule == "finite_diff":
                # central difference on log-ρ using the same rollout
                g_fd, Lp = fd_grad_dulog(
                    rollout_loss, ulog, w, b, z, u, jnp.asarray(rho), fd_eps)
                # optional sign guard for "sum" (mimic your NumPy behavior)
                if sign_guard_sum and loss_type == "sum":
                    r2 = float(r_norm * r_norm)
                    s2 = float(s_norm * s_norm)
                    g_an = 2.0 * (w_s * s2 - w_r * r2) / \
                        (w_s * s2 + w_r * r2 + 1e-12)
                    g_fd = float(jnp.sign(g_an)) * abs(g_fd)
                g_val = g_fd
                L_trial = float(Lp)

            elif update_rule == "blend":
                # mix exact and analytic for stability/speed
                rollout_loss_jit = jax.jit(rollout_loss)
                _, dL_dulog = jax.value_and_grad(rollout_loss_jit)(
                    jnp.asarray(ulog), w, b, z, u, jnp.asarray(rho)
                )
                g_exact = float(dL_dulog)
                g_ana = float(analytic_proxy_grad_from_norms(
                    r_norm, s_norm, loss_type, w_r, w_s, clip_res))
                g_val = (1.0 - blend_beta) * g_exact + blend_beta * g_ana
            else:
                raise ValueError(
                    "update_rule must be 'exact', 'analytic', 'finite_diff', or 'blend'")

            # optional gradient clip
            if gclip is not None:
                g_val = float(jnp.clip(g_val, -gclip, gclip))

            # trust-region step in log-ρ
            lo, hi = rho_bounds
            du = -alpha * g_val
            du = float(jnp.clip(du, jnp.log(
                1.0/trust_gamma), jnp.log(trust_gamma)))
            ulog = float(jnp.clip(ulog + du, jnp.log(lo), jnp.log(hi)))
            rho_new = float(jnp.exp(ulog))

            # keep y = rho*u constant
            u = (rho * u) / rho_new
            rho = rho_new

            if return_history:
                hist["g"].append(float(g_val))
                hist["L"].append(float(L_now))
                hist["L_trial"].append(float(L_trial))

    out = dict(w=w, b=b, rho=rho, iters=k + 1)
    if return_history:
        out["history"] = hist
    return out


# Optional: match NumPy precision for tighter parity
# from jax.config import config
# config.update("jax_enable_x64", True)

# --- dataset ---

def make_linear_svm_data_jax(n=400, d=20, seed=0, sep=2.0, flip_y=0.05):
    key = jax.random.PRNGKey(seed)
    key, subkey = jax.random.split(key)
    w_true = jax.random.normal(subkey, (d,))
    w_true = w_true / (jnp.linalg.norm(w_true) + 1e-12)

    mu_pos = +0.5 * sep * w_true
    mu_neg = -0.5 * sep * w_true

    n_pos = n // 2
    n_neg = n - n_pos

    key, subkey = jax.random.split(key)
    X_pos = jax.random.normal(subkey, (n_pos, d)) + mu_pos
    key, subkey = jax.random.split(key)
    X_neg = jax.random.normal(subkey, (n_neg, d)) + mu_neg

    X = jnp.concatenate([X_pos, X_neg], axis=0)
    y = jnp.concatenate([jnp.ones(n_pos), -jnp.ones(n_neg)], axis=0)

    if flip_y > 0:
        key, subkey = jax.random.split(key)
        m = int(flip_y * n)
        idx = jax.random.choice(subkey, n, (m,), replace=False)
        y = y.at[idx].set(-y[idx])

    return X, y

# --- helper to run one method and return history ---


def run_method(X, y, method, **kwargs):
    online = kwargs.get("online", True)
    # If offline, don't pass the method name as update_rule
    # placeholder; ignored when online=False
    update_rule = method if online else "analytic"

    out = admm_svm_jax_all(
        X, y,
        C=kwargs.get("C", 1.0),
        rho0=kwargs.get("rho0", 1.0),
        max_iter=kwargs.get("max_iter", 1500),
        abs_tol=kwargs.get("abs_tol", 1e-4),
        rel_tol=kwargs.get("rel_tol", 1e-3),
        online=online,
        loss_type=kwargs.get("loss_type", "balance"),     # "balance" or "sum"
        # "exact"|"analytic"|"finite_diff"|"blend"
        update_rule=update_rule,
        alpha=kwargs.get("alpha", 0.15),
        w_r=kwargs.get("w_r", 1.0),
        w_s=kwargs.get("w_s", 1.0),
        rho_bounds=kwargs.get("rho_bounds", (1e-4, 1e4)),
        clip_res=kwargs.get("clip_res", (1e-12, 1e12)),
        # used by exact/finite_diff/blend
        fd_steps=kwargs.get("fd_steps", 1),
        fd_eps=kwargs.get("fd_eps", 1e-4),                # used by finite_diff
        blend_beta=kwargs.get("blend_beta", 0.5),         # used by blend
        sign_guard_sum=kwargs.get("sign_guard_sum", True),
        trust_gamma=kwargs.get("trust_gamma", 1.5),
        gclip=kwargs.get("gclip", None),
        return_history=True,
        verbose=kwargs.get("verbose", False),
    )
    return out


# --- experiment config ---
n = 300
d = 40
seed = 42
sep = 2.0
flip_y = 0.05
X, y = make_linear_svm_data_jax(n, d, seed, sep, flip_y)

methods = {
    # "offline_0.1":     dict(online=False, loss_type="balance", rho0=0.1,),
    # "offline_1.0":     dict(online=False, loss_type="balance", rho0=1.0),
    # "offline_10.0":     dict(online=False, loss_type="balance", rho0=10.0,),
    # "exact":       dict(alpha=0.12, fd_steps=2, trust_gamma=1.5, loss_type="balance"),
    # "analytic":    dict(alpha=0.25, loss_type="balance"),
    # "finite_diff": dict(alpha=0.25, fd_steps=1, fd_eps=1e-4, sign_guard_sum=True, loss_type="balance"),
    # "blend":       dict(alpha=0.15, fd_steps=2, blend_beta=0.5, trust_gamma=1.5, loss_type="balance"),
    "offline_0.1":     dict(online=False, loss_type="sum", rho0=0.1,),
    "offline_1.0":     dict(online=False, loss_type="sum", rho0=1.0),
    "offline_10.0":     dict(online=False, loss_type="sum", rho0=10.0,),
    "exact":       dict(alpha=0.12, fd_steps=2, trust_gamma=1.5, loss_type="sum"),
    "analytic":    dict(alpha=0.25, loss_type="sum"),
    "finite_diff": dict(alpha=0.25, fd_steps=1, fd_eps=1e-4, sign_guard_sum=True, loss_type="sum"),
    "blend":       dict(alpha=0.15, fd_steps=2, blend_beta=0.5, trust_gamma=1.5, loss_type="sum"),

}

# run all methods
results = {}
for name, cfg in methods.items():
    out = run_method(X, y, name, **cfg)
    results[name] = out

# --- plotting ---
# 1) rho trajectories
plt.figure(figsize=(9, 4.8))
for name, out in results.items():
    plt.plot(out["history"]["rho"], label=name)
plt.xlabel("iteration")
plt.ylabel("rho")
plt.title("ρ trajectory (per method)")
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.)
plt.tight_layout()


# 2) residual norms (semilogy): plot ||r|| and ||s|| for each method
plt.figure(figsize=(9, 4.8))
for name, out in results.items():
    H = out["history"]
    plt.semilogy(H["r"], label=f"{name} : ||r||")
    plt.semilogy(H["s"], linestyle="--", label=f"{name} : ||s||")
plt.xlabel("iteration")
plt.ylabel("norm")
plt.title("Residual norms (log scale)")
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.)
plt.tight_layout()


# 3) objective monitor f(w)+g(z)
plt.figure(figsize=(9, 4.8))
for name, out in results.items():
    plt.plot(out["history"]["obj_fg"], label=name)
plt.xlabel("iteration")
plt.ylabel("f(w)+g(z)")
plt.title("Objective monitor")
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.)
plt.tight_layout()

# plt.show()

# --- iteration summary ---
summary = OrderedDict()
for name, out in results.items():
    H = out["history"]
    iters = out["iters"]
    acc = H["acc"][-1] if H["acc"] else float("nan")
    r_end, s_end = H["r"][-1], H["s"][-1]
    ep_end, ed_end = H["eps_pri"][-1], H["eps_dua"][-1]
    summary[name] = dict(
        iters=iters,
        acc=float(acc),
        r_end=float(r_end), eps_pri=float(ep_end),
        s_end=float(s_end), eps_dua=float(ed_end),
        rho_final=float(out["rho"]),
        obj_final=float(H["obj"][-1]),
    )

print("\n=== Iterations to convergence & finals ===")
for k, v in summary.items():
    print(f"{k:12s}  iters={v['iters']:4d}  acc={v['acc']:.3f}  "
          f"||r||={v['r_end']:.2e}<= {v['eps_pri']:.2e}  "
          f"||s||={v['s_end']:.2e}<= {v['eps_dua']:.2e}  "
          f"rho={v['rho_final']:.3g}  obj={v['obj_final']:.6f}")


# ===== save outputs =====
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
outdir = os.path.join("admm_svm_runs", f"run_{stamp}")
os.makedirs(outdir, exist_ok=True)

# save the three figures you just created
plt.figure(1)
plt.savefig(os.path.join(outdir, "rho_trajectory.png"),
            dpi=200, bbox_inches="tight")

plt.figure(2)
plt.savefig(os.path.join(outdir, "residuals_log.png"),
            dpi=200, bbox_inches="tight")

plt.figure(3)
plt.savefig(os.path.join(outdir, "objective_monitor.png"),
            dpi=200, bbox_inches="tight")

# save summary as CSV and TXT
csv_path = os.path.join(outdir, "summary.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "iters", "acc", "r_end", "eps_pri",
                    "s_end", "eps_dua", "rho_final", "obj_final"])
    for k, v in summary.items():
        writer.writerow([
            k, v["iters"], f"{v['acc']:.6f}",
            f"{v['r_end']:.6e}", f"{v['eps_pri']:.6e}",
            f"{v['s_end']:.6e}", f"{v['eps_dua']:.6e}",
            f"{v['rho_final']:.6e}", f"{v['obj_final']:.6f}"
        ])

txt_path = os.path.join(outdir, "summary.txt")
with open(txt_path, "w") as f:
    f.write(f"n={n}, d={d}, seed={seed}, sep={sep}, flip_y={flip_y}\n")
    f.write("=== Iterations to convergence & finals ===\n")
    for k, v in summary.items():
        f.write(
            f"{k:12s}  iters={v['iters']:4d}  acc={v['acc']:.3f}  "
            f"||r||={v['r_end']:.2e}<= {v['eps_pri']:.2e}  "
            f"||s||={v['s_end']:.2e}<= {v['eps_dua']:.2e}  "
            f"rho={v['rho_final']:.3g}  obj={v['obj_final']:.6f}\n"
        )

# also dump a JSON copy of summary
with open(os.path.join(outdir, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# (Optional) save the raw results (weights, histories, etc.)
with open(os.path.join(outdir, "results.pkl"), "wb") as f:
    pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)

print(f"\nSaved run artifacts to: {outdir}")
print(f" - Plots: rho_trajectory.png, residuals_log.png, objective_monitor.png")
print(f" - Tables: summary.csv, summary.txt, summary.json")
print(f" - Raw: results.pkl")


num_trials = 5
base_seed = 12345
n, d = 100, 20
sep, flip_y = 2.0, 0.05


def run_method(X, y, method_name, **kwargs):
    online = kwargs.get("online", True)
    update_rule = method_name if online else "analytic"  # ignored when online=False
    out = admm_svm_jax_all(
        X, y,
        C=kwargs.get("C", 1.0),
        rho0=kwargs.get("rho0", 1.0),
        max_iter=kwargs.get("max_iter", 1500),
        abs_tol=kwargs.get("abs_tol", 1e-4),
        rel_tol=kwargs.get("rel_tol", 1e-3),
        online=online,
        loss_type=kwargs.get("loss_type", "balance"),
        update_rule=update_rule,
        alpha=kwargs.get("alpha", 0.15),
        w_r=kwargs.get("w_r", 1.0),
        w_s=kwargs.get("w_s", 1.0),
        rho_bounds=kwargs.get("rho_bounds", (1e-4, 1e4)),
        clip_res=kwargs.get("clip_res", (1e-12, 1e12)),
        fd_steps=kwargs.get("fd_steps", 1),
        fd_eps=kwargs.get("fd_eps", 1e-4),
        blend_beta=kwargs.get("blend_beta", 0.5),
        sign_guard_sum=kwargs.get("sign_guard_sum", True),
        trust_gamma=kwargs.get("trust_gamma", 1.5),
        gclip=kwargs.get("gclip", None),
        return_history=True,
        verbose=False,
    )
    return out


# -------- main multi-run loop --------
iters_by_method = defaultdict(list)
acc_by_method = defaultdict(list)
converged_by_method = defaultdict(list)

for trial in trange(num_trials):
    seed = base_seed + trial
    X, y = make_linear_svm_data_jax(
        n=n, d=d, seed=seed, sep=sep, flip_y=flip_y)

    for name, cfg in methods.items():
        out = run_method(X, y, name, **cfg)
        H = out["history"]
        iters = out["iters"]
        # convergence check (Boyd-style)
        conv = (H["r"][-1] <= H["eps_pri"][-1]
                ) and (H["s"][-1] <= H["eps_dua"][-1])

        iters_by_method[name].append(iters)
        acc_by_method[name].append(float(H["acc"][-1]) if H["acc"] else np.nan)
        converged_by_method[name].append(bool(conv))

# -------- boxplot of iterations --------
labels = list(methods.keys())
data_iters = [iters_by_method[m] for m in labels]

plt.figure(figsize=(10, 4.8))
bp = plt.boxplot(data_iters, labels=labels, showfliers=False)
plt.ylabel("Iterations to convergence")
plt.title(
    f"ADMM-SVM: iterations over {num_trials} trials (n={n}, d={d}, sep={sep}, flip_y={flip_y})")
plt.tight_layout()

# -------- print + save summary --------
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
outdir = os.path.join("admm_svm_runs", f"boxplot_{stamp}")
os.makedirs(outdir, exist_ok=True)
plt.savefig(os.path.join(outdir, "boxplot_iterations.png"),
            dpi=200, bbox_inches="tight")

# build a small summary table
summary = OrderedDict()
for m in labels:
    its = np.array(iters_by_method[m], dtype=float)
    acc = np.array(acc_by_method[m], dtype=float)
    conv = np.array(converged_by_method[m], dtype=bool)

    summary[m] = dict(
        trials=num_trials,
        converged=int(conv.sum()),
        conv_rate=float(conv.mean()),
        iter_mean=float(np.mean(its)),
        iter_median=float(np.median(its)),
        iter_p90=float(np.percentile(its, 90)),
        acc_mean=float(np.nanmean(acc)),
        acc_median=float(np.nanmedian(acc)),
    )

print("\n=== Iterations boxplot summary ===")
for k, v in summary.items():
    print(f"{k:12s}  trials={v['trials']:3d}  conv={v['converged']:3d} ({100*v['conv_rate']:.1f}%)  "
          f"iters: mean={v['iter_mean']:.1f}, med={v['iter_median']:.1f}, p90={v['iter_p90']:.1f}  "
          f"acc: mean={v['acc_mean']:.3f}, med={v['acc_median']:.3f}")

# save CSV
csv_path = os.path.join(outdir, "iterations_summary.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "trials", "converged", "conv_rate",
                    "iter_mean", "iter_median", "iter_p90", "acc_mean", "acc_median"])
    for k, v in summary.items():
        writer.writerow([k, v["trials"], v["converged"], f"{v['conv_rate']:.6f}",
                         f"{v['iter_mean']:.3f}", f"{v['iter_median']:.3f}", f"{v['iter_p90']:.3f}",
                         f"{v['acc_mean']:.6f}", f"{v['acc_median']:.6f}"])

print(f"\nSaved: {os.path.abspath(outdir)}")
