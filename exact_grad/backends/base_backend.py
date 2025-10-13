# backends/base_backend.py
from __future__ import annotations
from typing import Tuple, Protocol, Any
import jax.numpy as jnp
import jax


class ADMMBackend(Protocol):
    """
    Minimal interface that the generic online-ADMM engine depends on.
    Your state can be any JAX PyTree (NamedTuple, dataclass, dict, etc.).
    """

    def init_state(self) -> Any:
        """Return initial state (PyTree)."""

    def one_step(self, state: Any, rho: jnp.ndarray
                 ) -> Tuple[Any, Tuple[jnp.ndarray, jnp.ndarray]]:
        """
        Run exactly ONE ADMM iteration with fixed rho on the given state.
        Return (next_state, (r, s)), where r and s are residual vectors (any shapes).
        """

    def step_loss(self, state: Any, rho: jnp.ndarray,
                  loss_type: str, w_s: float, w_r: float) -> jnp.ndarray:
        """
        Compute the 'online' per-step loss from residuals for the given state and rho.
        Must support 'bal' and 'sum'. If unsupported loss is requested, raise ValueError.
        """

    def epsilons(self, state: Any, eps_abs: float, eps_rel: float, rho: float
                 ) -> Tuple[float, float]:
        """Return (eps_pri, eps_dua) for Boyd-style stopping."""

    def obj_fg(self, state: Any) -> float:
        """Return f(x)+g(z) (or f(x)+g(y) for the L2-ball problem) as a Python float."""

    def online_update_rho(
        self,
        *,
        state_prev,         # state_k     (frozen for "one-step" loss)
        state_post,         # state_{k+1} (after real ADMM step at current ρ)
        rho: jnp.ndarray,
        eta: float,
        online: bool,
        online_type: str,   # "exact_grad" or "finite_diff"
        param: str,         # "rho" or "nu"
        loss_type: str,
        w_s: float, w_r: float,
        r_k: jnp.ndarray, s_k: jnp.ndarray,
        rho_clip: Tuple[float, float],
        gclip: float,
        nu_clip: Tuple[float, float],
        # step in log-space for 'nu' FD; size in rho-space for 'rho' FD
        fd_log_step: float = 1e-3,
        fd_steps: int = 1,          # unused here (no rollout)
    ) -> Tuple[jnp.ndarray, Any, Dict[str, float]]:

        if not online:
            L0 = float(self.step_loss(state_prev, rho, loss_type, w_s, w_r))
            return rho, state_post, {"g": 0.0, "L0": L0}

        # One-step loss on the frozen pre-update state
        def step_loss_wrapped(rho_scalar):
            rho_scalar = jnp.clip(rho_scalar, *rho_clip)
            return self.step_loss(state_prev, rho_scalar, loss_type, w_s, w_r)

        L0 = float(step_loss_wrapped(rho))

        if online_type == "exact_grad":
            # dL/drho via autodiff on the one-step loss
            dL_drho = jax.grad(step_loss_wrapped)(rho)
            dL_drho = jnp.clip(dL_drho, -gclip, gclip)

            if param == "rho":
                g = dL_drho
                rho_new = jnp.clip(rho - eta * g, *rho_clip)
                return rho_new, state_post, {"g": float(g), "L0": L0}
            else:
                # param == "nu": chain rule dL/dnu = rho * dL/drho
                nu = jnp.log(rho)
                dL_dnu = jnp.clip(rho * dL_drho, -gclip, gclip)
                nu = jnp.clip(nu - eta * dL_dnu, *nu_clip)
                rho_new = jnp.clip(jnp.exp(nu), *rho_clip)
                return rho_new, state_post, {"g": float(dL_dnu), "L0": L0}

        elif online_type == "finite_diff":
            h = jnp.asarray(fd_log_step, dtype=rho.dtype)

            if param == "rho":
                # FD in rho with correct denominators (respect clipping)
                rp = jnp.clip(rho + h, *rho_clip)
                rm = jnp.clip(rho - h, *rho_clip)

                def central():
                    denom = jnp.maximum(rp - rm, 1e-12)
                    return (step_loss_wrapped(rp) - step_loss_wrapped(rm)) / denom

                def onesided():
                    moved_up = float(rp) > float(rho)
                    up = (step_loss_wrapped(rp) - step_loss_wrapped(rho)) / \
                        jnp.maximum(rp - rho, 1e-12)
                    dn = (step_loss_wrapped(rho) - step_loss_wrapped(rm)) / \
                        jnp.maximum(rho - rm, 1e-12)
                    return jnp.where(moved_up, up, dn)

                two_sided = (float(rp) > float(rho)) & (float(rm) < float(rho))
                dL_drho = jnp.where(two_sided, central(), onesided())
                # projected-gradient at bounds to avoid chatter
                at_lo = jnp.isclose(rho, rho_clip[0])
                at_hi = jnp.isclose(rho, rho_clip[1])
                dL_drho = jnp.where(at_lo & (dL_drho < 0), 0.0, dL_drho)
                dL_drho = jnp.where(at_hi & (dL_drho > 0), 0.0, dL_drho)

                g = jnp.clip(dL_drho, -gclip, gclip)
                rho_new = jnp.clip(rho - eta * g, *rho_clip)
                # keep nu in sync (optional)
                return rho_new, state_post, {"g": float(g), "L0": L0}

            else:
                # param == "nu": FD in nu=log(rho) using multiplicative steps
                nu = jnp.log(rho)
                rp = jnp.clip(rho * jnp.exp(h),  *rho_clip)
                rm = jnp.clip(rho * jnp.exp(-h), *rho_clip)

                nu_p = jnp.log(rp)
                nu_m = jnp.log(rm)

                if float(nu_p) == float(nu_m):
                    dL_dnu = jnp.array(0.0, dtype=rho.dtype)
                else:
                    # ~ 2h unless clipping hits
                    denom = jnp.maximum(nu_p - nu_m, 1e-12)
                    dL_dnu = (step_loss_wrapped(rp) -
                              step_loss_wrapped(rm)) / denom

                # projected-gradient at bounds in nu-space
                at_lo = jnp.isclose(rho, rho_clip[0])
                at_hi = jnp.isclose(rho, rho_clip[1])
                dL_dnu = jnp.where(at_lo & (dL_dnu < 0), 0.0, dL_dnu)
                dL_dnu = jnp.where(at_hi & (dL_dnu > 0), 0.0, dL_dnu)

                g = jnp.clip(dL_dnu, -gclip, gclip)
                nu = jnp.clip(nu - eta * g, *nu_clip)
                rho_new = jnp.clip(jnp.exp(nu), *rho_clip)
                return rho_new, state_post, {"g": float(g), "L0": L0}

        else:
            raise ValueError(
                "online_type must be 'exact_grad' or 'finite_diff'")
