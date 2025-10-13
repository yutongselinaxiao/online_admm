# backends/svm.py
from __future__ import annotations
from typing import NamedTuple, Tuple
import jax.numpy as jnp
from .base_backend import ADMMBackend
import jax


def safe_norm(x: jnp.ndarray) -> jnp.ndarray:
    eps = 1e-12 if x.dtype == jnp.float64 else 1e-6
    return jnp.sqrt(jnp.sum(x * x) + eps)


def hinge_prox(v: jnp.ndarray, lam) -> jnp.ndarray:
    # lam can be a scalar array; cast to v.dtype and broadcast
    lam = jnp.asarray(lam, v.dtype)
    # piecewise prox for hinge
    x = v
    x = jnp.where((v > 0) & (v < lam), 0.0, x)
    x = jnp.where(v >= lam, v - lam, x)
    return x


class SVMState(NamedTuple):
    w: jnp.ndarray
    b: jnp.ndarray
    z: jnp.ndarray
    z_prev: jnp.ndarray
    u: jnp.ndarray


class SVMBackend(ADMMBackend):
    """
    Linear SVM (hinge-loss, primal split):
      min (1/2)||w||^2 + C * sum_i max(0, z_i)
      s.t.  D(X w + b e) + z = 1
    """

    def __init__(self, X: jnp.ndarray, y: jnp.ndarray, C: float):
        y = y.reshape(-1)
        assert jnp.all((y == 1) | (y == -1)), "labels must be ±1"
        self.X = X
        self.y = y
        # Store C as a JAX scalar so it plays nicely with tracing/dtypes
        self.C = jnp.asarray(C, dtype=X.dtype)

        n, d = X.shape
        self._init = SVMState(
            w=jnp.zeros(d, X.dtype),
            b=jnp.array(0.0, X.dtype),
            z=jnp.zeros(n, X.dtype),
            z_prev=jnp.zeros(n, X.dtype),
            u=jnp.zeros(n, X.dtype),
        )

    def init_state(self) -> SVMState:
        return self._init

    def one_step(self, state: SVMState, rho: jnp.ndarray
                 ) -> Tuple[SVMState, Tuple[jnp.ndarray, jnp.ndarray]]:
        X, y, C = self.X, self.y, self.C
        w, b, z, z_prev, u = state
        n, d = X.shape
        e = jnp.ones(n, dtype=X.dtype)

        # q = z - 1 + u
        q = z - e + u
        yq = y * q

        # Block system for (w, b)
        XTX = X.T @ X
        Xe = X.T @ e
        n1 = jnp.asarray(float(n), dtype=X.dtype)

        K11 = XTX + (1.0 / rho) * jnp.eye(d, dtype=X.dtype)
        K12 = Xe
        K21 = Xe.T
        K22 = n1
        K = jnp.block([[K11, K12[:, None]],
                       [K21[None, :], K22[None, None]]])

        rhs = jnp.concatenate([-(X.T @ yq), jnp.array([-(y @ q)], X.dtype)])
        import jax.scipy.linalg as jsp
        c, lower = jsp.cho_factor(K, lower=True, check_finite=False)
        sol = jsp.cho_solve((c, lower), rhs, check_finite=False)

        w_new = sol[:d]
        b_new = sol[d]

        # z-prox at v = 1 - D(Xw + b e) - u
        Ax = y * (X @ w_new + b_new)
        v = 1.0 - Ax - u
        lam = C / rho
        z_new = hinge_prox(v, lam=lam)

        # dual & residuals
        r_vec = Ax + z_new - 1.0
        u_new = u + r_vec

        zd = z_new - z_prev
        s_w = rho * (X.T @ (y * zd))
        s_b = rho * jnp.sum(y * zd)
        s_vec = jnp.concatenate([s_w, s_b[None]])

        next_state = SVMState(w_new, b_new, z_new, z, u_new)
        return next_state, (r_vec, s_vec)

    def _step_loss_from_residuals(self, r, s, loss_type, w_s, w_r) -> jnp.ndarray:
        R = safe_norm(r)
        S = safe_norm(s)
        if loss_type == "bal":
            return (jnp.log(S) - jnp.log(R))**2
        elif loss_type == "sum":
            eps = 1e-24 if r.dtype == jnp.float64 else 1e-12
            return jnp.log(w_s * (S**2) + w_r * (R**2) + eps)
        else:
            raise ValueError(
                "For SVM backend, loss_type must be 'bal' or 'sum' (no 'lyap').")

    def step_loss(self, state: SVMState, rho: jnp.ndarray,
                  loss_type: str, w_s: float, w_r: float) -> jnp.ndarray:
        next_state, (r, s) = self.one_step(state, rho)
        return self._step_loss_from_residuals(r, s, loss_type, w_s, w_r)

    def rollout_loss(self,
                     from_state: SVMState,
                     u_trial: jnp.ndarray,
                     rho_trial: jnp.ndarray,
                     steps: int,
                     loss_type: str,
                     w_s: float,
                     w_r: float) -> jnp.ndarray:
        """
        Roll out `steps` ADMM iterations at fixed rho_trial, starting from
        `from_state` but replacing its scaled dual with u_trial.
        Return the step-loss on the **last** step residuals (online loss).
        """
        # replace u, keep others
        st = SVMState(from_state.w, from_state.b, from_state.z,
                      from_state.z_prev, u_trial)

        r = jnp.zeros_like(from_state.u)
        s = jnp.zeros(from_state.w.shape[0] + 1, dtype=from_state.w.dtype)

        def body(carry, _):
            st_ = carry
            st_next, (r_, s_) = self.one_step(st_, rho_trial)
            return st_next, (r_, s_)
        # scan to run `steps` times; keep only last residuals
        st, (r, s) = jax.lax.scan(lambda c, _: body(c, _),
                                  st, xs=None, length=int(steps))
        return self._step_loss_from_residuals(r, s, loss_type, w_s, w_r)

    def epsilons(self, state: SVMState, eps_abs: float, eps_rel: float, rho: jnp.ndarray) -> Tuple[float, float]:
        X, y = self.X, self.y
        w, b, z, _, u = state
        n, d = X.shape
        n1 = jnp.asarray(float(n), dtype=X.dtype)
        Ax = y * (X @ w + b)
        Ax_norm = safe_norm(Ax)
        z_norm = safe_norm(z)
        c_norm = jnp.sqrt(n1)
        eps_pri = jnp.sqrt(n1) * eps_abs + eps_rel * \
            jnp.maximum(jnp.maximum(Ax_norm, z_norm), c_norm)

        lam = rho * u                              # λ = ρ u
        Atu = jnp.concatenate(
            [X.T @ (y * lam), jnp.array([jnp.sum(y * lam)], X.dtype)])
        eps_dua = jnp.sqrt(d + 1) * eps_abs + eps_rel * safe_norm(Atu)
        return float(eps_pri), float(eps_dua)

    def obj_fg(self, state: SVMState) -> float:
        w, _, z, _, _ = state
        C = self.C.astype(z.dtype)
        f_val = 0.5 * jnp.dot(w, w)
        g_val = C * jnp.sum(jnp.maximum(0.0, z))
        return float(f_val + g_val)

    def online_update_rho(
        self,
        *,
        state_prev: SVMState,
        state_post: SVMState,
        rho: jnp.ndarray,
        eta: float,
        online: bool,
        # "exact_grad" or "finite_diff"  (we force FD for SVM)
        online_type: str,
        param: str,         # "rho" or "nu" (we always use log-ρ FD here)
        loss_type: str,
        w_s: float, w_r: float,
        r_k: jnp.ndarray, s_k: jnp.ndarray,
        rho_clip: Tuple[float, float],
        gclip: float,
        nu_clip: Tuple[float, float],
        fd_log_step: float = 0.05,
        fd_steps: int = 1,
    ) -> Tuple[jnp.ndarray, SVMState, Dict[str, float]]:
        """
        Stable log-ρ finite-difference tuner for ADMM-SVM.

        Key points:
          - Do NOT rescale u; online ADMM changes ρ while keeping u fixed.
          - Use log-ρ perturbations and divide by the ACTUAL clipped difference.
          - Evaluate both losses from the SAME frozen state (state_post).
        """

        # If not online, no change
        if not online:
            L0 = float(self.step_loss(state_prev, rho, loss_type, w_s, w_r))
            return rho, state_post, {"g": 0.0, "L0": L0}

        # Always use FD in log-ρ for SVM (exact_grad tends to be unstable through hinge prox)
        nu = jnp.log(rho)

        # Respect both rho_clip and nu_clip (take intersection in log-space)
        lo, hi = rho_clip
        log_lo_rho, log_hi_rho = jnp.log(lo), jnp.log(hi)
        log_lo = jnp.maximum(log_lo_rho, nu_clip[0])
        log_hi = jnp.minimum(log_hi_rho, nu_clip[1])

        # Pure loss wrapper: evaluates loss after 'fd_steps' from the SAME frozen state_post.
        # IMPORTANT: rollout_loss must NOT mutate state_post in-place.
        def L_at(nu_trial: jnp.ndarray) -> jnp.ndarray:
            nu_trial = jnp.clip(nu_trial, log_lo, log_hi)
            rho_trial = jnp.exp(nu_trial)
            # Do NOT rescale u; online ADMM uses current u as-is when ρ changes.
            return self.rollout_loss(
                from_state=state_post,
                u_trial=state_post.u,     # keep u fixed
                rho_trial=rho_trial,
                steps=fd_steps,
                loss_type=loss_type,
                w_s=w_s, w_r=w_r
            )

        # Central difference when both sides are inside bounds; otherwise one-sided with actual denom
        h = jnp.asarray(fd_log_step, dtype=rho.dtype)
        nu_p = jnp.clip(nu + h, log_lo, log_hi)
        nu_m = jnp.clip(nu - h, log_lo, log_hi)

        # Current loss (for logging)
        L0 = float(L_at(nu))

        # Decide scheme
        can_central = (float(nu_p) > float(nu)) & (float(nu_m) < float(nu))

        def central_fd():
            Lp = L_at(nu_p)
            Lm = L_at(nu_m)
            denom = jnp.maximum(nu_p - nu_m, 1e-12)
            return (Lp - Lm) / denom

        def one_sided_fd():
            moved_up = float(nu_p) > float(nu)
            # up-side if possible; else down-side

            def up():
                Lp = L_at(nu_p)
                denom = jnp.maximum(nu_p - nu, 1e-12)
                return (Lp - jnp.asarray(L0, rho.dtype)) / denom

            def down():
                Lm = L_at(nu_m)
                denom = jnp.maximum(nu - nu_m, 1e-12)
                return (jnp.asarray(L0, rho.dtype) - Lm) / denom
            return jnp.where(moved_up, up(), down())

        g_nu = jnp.where(can_central, central_fd(), one_sided_fd())

        # Optional direction guard for "sum" loss (keeps direction consistent with residual balance)
        if loss_type == "sum":
            r2 = jnp.linalg.norm(r_k)**2
            s2 = jnp.linalg.norm(s_k)**2
            g_an = 2.0 * (w_s * s2 - w_r * r2) / (w_s * s2 + w_r * r2 + 1e-12)
            # Keep FD magnitude but align/limit by analytic sign & a soft cap
            g_nu = jnp.sign(g_an) * jnp.minimum(jnp.abs(g_nu), 2.0)

        # Clip gradient and take a projected step in log-ρ
        g_nu = jnp.clip(g_nu, -gclip, gclip)
        nu_new = jnp.clip(nu - eta * g_nu, log_lo, log_hi)
        rho_new = jnp.exp(nu_new)

        # Do NOT rescale u here; keep ADMM state as-is (true online behavior)
        # Return state_post unchanged except for the updated rho we will use next step
        return rho_new, state_post, {"g": float(g_nu), "L0": L0}
