from typing import NamedTuple, Tuple, Optional, Dict, List
import jax
import jax.numpy as jnp
from jax import lax
from tqdm import trange
import matplotlib.pyplot as plt
import os
import re
import numpy as np


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def method_label(k: Tuple[str, bool, str, str]) -> str:
    loss_type, online, online_type, param = k
    if online:
        return f"{loss_type} | {online_type} | {param}"
    else:
        return f"{loss_type} | offline"


def align_to_min_length(arrs: List[np.ndarray]) -> np.ndarray:
    """Stack 1D arrays by truncating to the shortest length. Returns (runs, min_len)."""
    min_len = min(len(a) for a in arrs)
    return np.vstack([np.asarray(a[:min_len]) for a in arrs])


def sanitize(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name).strip("_")

# ---------- plotting: twin-axis per method ----------


def _safe_name(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', s).strip('_')


def _method_label(k: Tuple[str, bool, str, str]) -> str:
    loss_type, online, online_type, param = k
    return f"{loss_type} | {online_type} | {param}" if online else f"{loss_type} | offline"


def plot_cv_obj_twin_per_method(
    constraint_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    # pass obj_fg here
    obj_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    outdir: str,
    ylog_cv: bool = True,
    ylog_obj: bool = False,
    show_mean_band: bool = True,
    alpha_runs: float = 0.25,
):
    os.makedirs(outdir, exist_ok=True)

    # Hard-set contrasting colors (never rely on axis color cycles)
    color_cv = 'tab:blue'    # constraint ||x - y||
    color_ob = 'tab:orange'  # objective f(x) + g(z)

    for k in sorted(constraint_hist.keys()):
        cv_runs = constraint_hist.get(k, [])
        ob_runs = obj_hist.get(k, [])
        if not cv_runs or not ob_runs:
            continue

        min_len = min(min(len(a) for a in cv_runs), min(len(b)
                      for b in ob_runs))
        cv = np.vstack([np.asarray(a[:min_len]) for a in cv_runs])
        ob = np.vstack([np.asarray(b[:min_len]) for b in ob_runs])

        mean_cv, std_cv = cv.mean(0), cv.std(0)
        mean_ob, std_ob = ob.mean(0), ob.std(0)
        x = np.arange(min_len)

        fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
        ax2 = ax1.twinx()

        # Individual runs (faint) — explicit colors
        for r in cv:
            ax1.plot(x, r, color=color_cv, alpha=alpha_runs,
                     linewidth=1.0, zorder=2)
        for r in ob:
            ax2.plot(x, r, color=color_ob, alpha=alpha_runs,
                     linewidth=1.0, zorder=2)

        # Mean lines — explicit colors, full opacity
        l1, = ax1.plot(x, mean_cv, color=color_cv, linewidth=2.6,
                       label=r"constraint $\|x-y\|$", zorder=4)
        l2, = ax2.plot(x, mean_ob, color=color_ob, linewidth=2.6,
                       label=r"objective $f(x)+g(z)$", zorder=4)

        # Shaded mean±std — explicit colors
        if show_mean_band:
            ax1.fill_between(x, mean_cv-std_cv, mean_cv+std_cv,
                             color=color_cv, alpha=0.18, zorder=1)
            ax2.fill_between(x, mean_ob-std_ob, mean_ob+std_ob,
                             color=color_ob, alpha=0.18, zorder=1)

        if ylog_cv:
            ax1.set_yscale("log")
        if ylog_obj:
            ax2.set_yscale("log")

        ax1.set_xlabel("Iteration")
        ax1.set_ylabel(r"Constraint violation $\|x-y\|$", color=color_cv)
        ax2.set_ylabel(r"Objective $f(x)+g(z)$", color=color_ob)
        ax1.tick_params(axis='y', colors=color_cv)
        ax2.tick_params(axis='y', colors=color_ob)

        ax1.set_title(
            f"{_method_label(k)} — constraint & objective vs iteration")
        ax1.grid(True, which='both', linestyle=':', alpha=0.6)

        # Legend outside
        ax1.legend([l1, l2], [l1.get_label(), l2.get_label()],
                   loc="center left", bbox_to_anchor=(1, 0.5))

        fig.tight_layout()
        outpath = os.path.join(
            outdir, f"{_safe_name(_method_label(k))}_cv_obj_twin.png")
        fig.savefig(outpath, dpi=160, bbox_inches='tight')
        plt.close(fig)

# ---------- boxplot: iterations to finish ----------


def plot_iters_boxplot(
    iters_dict: Dict[Tuple[str, bool, str, str], List[int]],
    outpath: str,
    order_keys: List[Tuple[str, bool, str, str]] = None
):
    ensure_dir(os.path.dirname(outpath) or ".")
    if order_keys is None:
        order_keys = sorted(iters_dict.keys())
    labels = [method_label(k) for k in order_keys]
    series = [iters_dict[k] for k in order_keys]
    plt.figure(figsize=(12, 5))
    plt.boxplot(series, tick_labels=labels, showfliers=False)
    plt.ylabel("Iterations to finish")
    plt.title("Iterations to convergence across trials")
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    plt.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close()


def method_key(loss_type: str, online: bool, online_type: str, param: str) -> Tuple[str, bool, str, str]:
    return (loss_type, online, online_type, param)


def aggregate_final_metrics(
    constraint_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    obj_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]]
) -> Tuple[Dict[Tuple[str, bool, str, str], List[float]],
           Dict[Tuple[str, bool, str, str], List[float]]]:
    """
    Take final values per trial for each method.
    Returns (final_constraints, final_objectives) as dicts method->list[float].
    """
    finals_c = {}
    finals_o = {}
    for k, runs in constraint_hist.items():
        finals_c[k] = [float(np.asarray(run)[-1])
                       for run in runs if len(run) > 0]
    for k, runs in obj_hist.items():
        finals_o[k] = [float(np.asarray(run)[-1])
                       for run in runs if len(run) > 0]
    return finals_c, finals_o


def plot_boxplot_metric(
    data: Dict[Tuple[str, bool, str, str], List[float]],
    title: str,
    ylabel: str,
    outpath: str,
    order_keys: List[Tuple[str, bool, str, str]] = None
):
    """
    Boxplot of scalar-per-trial metric across methods.
    """
    ensure_dir(os.path.dirname(outpath) or ".")
    if order_keys is None:
        order_keys = sorted(data.keys())
    labels = [method_label(k) for k in order_keys]
    series = [data[k] for k in order_keys]

    plt.figure(figsize=(12, 5))
    plt.boxplot(series, labels=labels, showfliers=False)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    plt.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close()


def plot_rho_trajectories_all(
    rho_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    title: str,
    outpath: str,
    y_log: bool = True,
    show_mean_band: bool = True,
    alpha_runs: float = 0.35
):
    """
    For each method: plot all runs (thin) and mean±std (thick band) on one figure.
    If you prefer one figure per method, call this inside a loop over keys.
    """
    ensure_dir(os.path.dirname(outpath) or ".")
    plt.figure(figsize=(12, 6))

    # distinct but simple cycling of linestyles/markers
    linestyles = ['-', '--', '-.', ':']
    ls_idx = 0

    for k in sorted(rho_hist.keys()):
        runs = rho_hist[k]
        if len(runs) == 0:
            continue
        stack = align_to_min_length([np.asarray(r) for r in runs])
        mean = stack.mean(axis=0)
        std = stack.std(axis=0)

        # plot individual runs
        for r in stack:
            plt.plot(r, linestyle=linestyles[ls_idx %
                     len(linestyles)], alpha=alpha_runs)

        # mean ± std band
        if show_mean_band:
            x = np.arange(len(mean))
            plt.plot(mean, linewidth=2.5, label=method_label(k))
            plt.fill_between(x, mean-std, mean+std, alpha=0.15)

        ls_idx += 1

    if y_log:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho$")
    plt.title(title)
    # Put legend outside to avoid covering lines
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.grid(True, which='both', linestyle=':')
    plt.tight_layout()
    plt.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close()


def plot_rho_trajectories_per_method(
    rho_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    outdir: str,
    y_log: bool = True
) -> List[str]:
    """
    One figure per method: all runs + mean±std.
    Returns list of saved filepaths.
    """
    os.makedirs(outdir, exist_ok=True)
    saved = []

    for k in sorted(rho_hist.keys()):
        runs = rho_hist[k]
        if not runs:
            continue

        # stack to shortest length
        min_len = min(len(r) for r in runs)
        stack = np.vstack([np.asarray(r[:min_len]) for r in runs])
        mean = stack.mean(axis=0)
        std = stack.std(axis=0)
        x = np.arange(min_len)

        fig, ax = plt.subplots(figsize=(9, 4))
        for r in stack:
            ax.plot(x, r, alpha=0.35)

        ax.plot(x, mean, linewidth=2.5, label=f"mean: {method_label(k)}")
        ax.fill_between(x, mean-std, mean+std, alpha=0.2)

        if y_log:
            ax.set_yscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"$\rho$")
        ax.set_title(f"ρ Trajectories — {method_label(k)}")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        ax.grid(True, which='both', linestyle=':')
        fig.tight_layout()

        # build a FILE path; don't overwrite 'outdir'
        fname = f"{_safe_name(method_label(k))}.png"
        fpath = os.path.join(outdir, fname)
        plt.savefig(fpath, dpi=160, bbox_inches='tight')
        plt.close(fig)

        saved.append(fpath)

    return saved


# (optional, can remove if you prefer float32)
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


def plot_rho_vs_iter(log, title: str = "rho vs Iterations", outdir: Optional[str] = None, label: Optional[str] = None, y_log: bool = False):
    """
    Plot rho history over iterations.
    log: OnlineLog returned by online_admm
    """
    plt.figure(figsize=(8, 4))
    if label is None:
        plt.plot(log, label=r"$\rho$")
    else:
        plt.plot(log, label=label)
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho$")
    if y_log:
        plt.yscale("log")
    plt.title(title)
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{outdir}/{title.replace(' ', '_')}.png", bbox_inches='tight')


def plot_loss_or_obj_vs_iter(log, label, title: str = "Objective vs Iterations", outdir: Optional[str] = None):
    """
    Plot objective (loss) history over iterations.
    log: OnlineLog returned by online_admm
    """
    plt.figure(figsize=(8, 4))
    plt.plot(log, label=label)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{outdir}/{title.replace(' ', '_')}.png", bbox_inches='tight')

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
    s_next = rho * (y_next - y_prev)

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
    }
    return state, rho, logs


def generate_synthetic_data(key, m, n, noise_level=0.05, seed=0):
    A = jax.random.normal(key, (m, n)) / jnp.sqrt(m)
    x_true = jax.random.normal(key, (n,))
    x_true = x_true / (safe_norm(x_true))
    b = A @ x_true + noise_level * jax.random.normal(key, (m,))
    return A, b, x_true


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
