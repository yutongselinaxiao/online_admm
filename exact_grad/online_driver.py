# online_driver.py
from __future__ import annotations
from typing import Any
import jax
import jax.numpy as jnp
from exact_grad.backends.base_backend import ADMMBackend
from tqdm import trange


def _safe_norm(x):
    # tiny epsilon so values are > 0 for log plots and to avoid nan in logs
    return jnp.linalg.norm(x) + 1e-12


def fd_grad(loss_fn, rho: jnp.ndarray, h: float = 1e-3) -> jnp.ndarray:
    rp = rho + h
    rm = rho - h
    return (loss_fn(rp) - loss_fn(rm)) / (2*h)


def online_admm(
    backend: ADMMBackend,
    max_it: int = 2000,
    rho0: float = 1.0,
    eta: float = 1e-2,
    online: bool = True,
    online_type: str = "exact_grad",  # "exact_grad" or "finite_diff"
    # "bal", "sum" (and "lyap" only if backend supports it)
    loss_type: str = "bal",
    w_s: float = 1.0, w_r: float = 1.0,
    param: str = "nu",                # "rho" or "nu"
    rho_clip=(1e-6, 1e6),
    gclip: float = 1e3,
    nu_clip=(-30.0, 30.0),
    eps_abs: float = 1e-4, eps_rel: float = 1e-3,
    fd_log_step: float = 0.05,   # passed through to backend
    fd_steps: int = 1,
):
    state = backend.init_state()
    rho = jnp.asarray(rho0, dtype=jnp.float32)
    nu = jnp.log(rho)

    # loss on a FROZEN state (one-step lookahead)
    def step_loss_wrapped(rho_scalar, frozen_state):
        return backend.step_loss(frozen_state, jnp.clip(rho_scalar, *rho_clip),
                                 loss_type, w_s, w_r)

    grad_step_loss = jax.grad(
        step_loss_wrapped) if online_type == "exact_grad" else None

    rho_hist, loss_hist, r_hist, s_hist, obj, obj_fg = [], [], [], [], [], []

    for _ in trange(max_it, desc=f"Online ADMM ({backend.__class__.__name__})", ncols=90):
        # forward step
        state_next, (r_k, s_k) = backend.one_step(
            state, jnp.clip(rho, *rho_clip))
        L_k = step_loss_wrapped(rho, state)  # loss on frozen state

        # 1) forward (real) ADMM step at current rho
        state_next, (r_k, s_k) = backend.one_step(
            state, jnp.clip(rho, *rho_clip))

        # (optional) one-step loss on frozen state for logging
        L_k = float(backend.step_loss(state, rho, loss_type, w_s, w_r))

        # 2) backend-specific online update of rho (may also tweak state_next)
        rho, state_next, upd_logs = backend.online_update_rho(
            state_prev=state,
            state_post=state_next,
            rho=rho,
            eta=eta,
            online=online,
            online_type=online_type,
            param=param,
            loss_type=loss_type,
            w_s=w_s, w_r=w_r,
            r_k=r_k, s_k=s_k,
            rho_clip=rho_clip,
            gclip=gclip,
            nu_clip=nu_clip,
            fd_log_step=fd_log_step,
            fd_steps=fd_steps,
        )
        # logs
        rho_hist.append(float(rho))
        loss_hist.append(float(L_k))
        r_hist.append(float(_safe_norm(r_k)))
        s_hist.append(float(_safe_norm(s_k)))
        obj_fg.append(float(backend.obj_fg(state_next)))
        # Optional: a simple 'obj' stream; for L2 it's the same as obj_fg
        obj.append(obj_fg[-1])

        # stopping
        eps_pri, eps_dua = backend.epsilons(
            state_next, eps_abs, eps_rel, rho=rho)
        if (r_hist[-1] <= eps_pri) and (s_hist[-1] <= eps_dua):
            state = state_next
            break

        state = state_next

    logs = {
        "rho_hist": jnp.array(rho_hist),
        "loss_hist": jnp.array(loss_hist),
        "r_norm_hist": jnp.array(r_hist),
        "s_norm_hist": jnp.array(s_hist),
        "iters": len(rho_hist),
        "obj": jnp.array(obj),
        "obj_fg": jnp.array(obj_fg),
    }
    return state, rho, logs
