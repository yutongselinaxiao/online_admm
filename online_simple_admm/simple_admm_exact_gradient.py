from typing import NamedTuple, Tuple, Optional
import jax
import jax.numpy as jnp
from jax import lax
from tqdm import trange
import matplotlib.pyplot as plt
import os
import re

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
    loss_type: str = "bal",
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

    for k in trange(max_it, desc=f"Online ADMM, loss={loss_type}, param={param}"):
        # Take one ADMM step (forward)
        state_next, (r_k, s_k) = admm_one_step(
            state, jnp.clip(rho, *rho_clip), A, b)

        # Compute per-step loss and autodiff grad wrt rho using the *previous* state
        L_k = one_step_loss(rho, state)           # value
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

        # Log & stopping
        rho_hist.append(float(rho))
        loss_hist.append(float(L_k))
        r_norm = float(safe_norm(r_k))
        s_norm = float(safe_norm(s_k))
        r_hist.append(r_norm)
        s_hist.append(s_norm)
        obj.append(float(0.5 * jnp.sum((A @ state_next.x - b)**2)))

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
    }
    return state, rho, logs


# -------- quick usage example --------
if __name__ == "__main__":
    key = jax.random.key(0)
    m, n = 80, 50
    A = jax.random.normal(key, (m, n)) / jnp.sqrt(m)
    x_true = jax.random.normal(key, (n,))
    x_true = x_true / (safe_norm(x_true))
    b = A @ x_true + 0.05 * jax.random.normal(key, (m,))

    summary_path = f"{root_dir}/summary.txt"
    with open(summary_path, "w") as f:
        for loss_type, param in [("bal", "rho"), ("bal", "nu"), ("sum", "rho"), ("sum", "nu"), ("lyap", "rho"), ("lyap", "nu")]:
            print(
                f"\n=== Running online ADMM with loss_type={loss_type}, param={param} ===")
            state, rho_final, logs = online_admm(
                A, b, max_it=1000, rho0=1.0, eta=5e-2,
                loss_type=loss_type, param=param, eps_abs=1e-4, eps_rel=1e-3
            )
            outdir = f"{root_dir}/loss_{loss_type}_param_{param}"
            import os
            os.makedirs(outdir, exist_ok=True)
            plot_rho_vs_iter(
                logs["rho_hist"], title="Rho trajectory", outdir=outdir, y_log=True)
            plot_loss_or_obj_vs_iter(
                logs["loss_hist"], label="Step Loss", title="Step Loss trajectory", outdir=outdir)
            plot_loss_or_obj_vs_iter(
                logs["obj"], label="Objective", title="Objective trajectory", outdir=outdir)
            f.write(
                f"=== Summary for loss_type={loss_type}, param={param} ===\n")
            f.write(f"final rho: {float(rho_final)}\n")
            f.write(f"iters: {logs['iters']}\n")
            f.write(
                f"last ||r||, ||s||: {float(logs['r_norm_hist'][-1])}, {float(logs['s_norm_hist'][-1])}\n\n")

    print(f"\nSummary of all runs saved to {summary_path}")
    print(
        f"All plots saved to {root_dir}/loss_<type>_param_<type>/ directories.")
