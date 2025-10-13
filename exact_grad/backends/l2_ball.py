# backends/l2_ball.py
from __future__ import annotations
from typing import NamedTuple, Tuple
import jax.numpy as jnp
from jax import lax
from .base_backend import ADMMBackend


def safe_norm(x: jnp.ndarray) -> jnp.ndarray:
    eps = 1e-12 if x.dtype == jnp.float64 else 1e-6
    return jnp.sqrt(jnp.sum(x * x) + eps)


def proj_unit_ball(v: jnp.ndarray) -> jnp.ndarray:
    nrm = safe_norm(v)
    return lax.cond(nrm <= 1.0, lambda _: v, lambda _: v / nrm, operand=None)


class L2State(NamedTuple):
    x: jnp.ndarray
    y: jnp.ndarray
    lam: jnp.ndarray
    y_prev: jnp.ndarray


class L2BallBackend(ADMMBackend):
    """
    Problem:
      min_x 1/2 ||Ax - b||^2  s.t.  ||y|| <= 1,  x = y
    Split ADMM with projection onto the unit ball.
    """

    def __init__(self, A: jnp.ndarray, b: jnp.ndarray):
        self.A = A
        self.b = b
        n = A.shape[1]
        z = jnp.zeros(n, dtype=A.dtype)
        self._init = L2State(z, z, z, z)

    def init_state(self) -> L2State:
        return self._init

    def one_step(self, state: L2State, rho: jnp.ndarray
                 ) -> Tuple[L2State, Tuple[jnp.ndarray, jnp.ndarray]]:
        A, b = self.A, self.b
        xk, yk, lamk, y_prev = state
        n = xk.shape[0]

        I = jnp.eye(n, dtype=A.dtype)
        M = A.T @ A + rho * I
        h = A.T @ b + rho * yk - lamk
        x_next = jnp.linalg.solve(M, h)

        v = x_next + lamk / rho
        y_next = proj_unit_ball(v)

        lam_next = lamk + rho * (x_next - y_next)

        r_next = x_next - y_next
        s_next = rho * (y_next - y_prev)

        next_state = L2State(x_next, y_next, lam_next, yk)
        return next_state, (r_next, s_next)

    def _step_loss_from_residuals(self, r, s, loss_type, w_s, w_r,
                                  *, rho=None, y=None, lam=None) -> jnp.ndarray:
        R = safe_norm(r)
        S = safe_norm(s)
        if loss_type == "bal":
            return (jnp.log(S) - jnp.log(R))**2
        elif loss_type == "sum":
            return jnp.log(w_s * (S**2) + w_r * (R**2))
        elif loss_type == "lyap":
            assert (rho is not None) and (y is not None) and (lam is not None)
            return (jnp.dot(lam, lam) / (rho + 1e-12)) + (rho * jnp.dot(y, y))
        else:
            raise ValueError("loss_type must be 'bal', 'sum', or 'lyap'.")

    def step_loss(self, state: L2State, rho: jnp.ndarray,
                  loss_type: str, w_s: float, w_r: float) -> jnp.ndarray:
        next_state, (r, s) = self.one_step(state, rho)
        return self._step_loss_from_residuals(
            r, s, loss_type, w_s, w_r, rho=rho, y=next_state.y, lam=next_state.lam
        )

    def epsilons(self, state: L2State, eps_abs: float, eps_rel: float, rho: float) -> Tuple[float, float]:
        x, y, lam, _ = state
        n = x.shape[0]
        nrt = jnp.sqrt(n)
        max_term = jnp.maximum(jnp.maximum(safe_norm(x), safe_norm(y)), 1.0)
        eps_pri = nrt * eps_abs + eps_rel * max_term
        eps_dua = nrt * eps_abs + eps_rel * safe_norm(lam)
        return float(eps_pri), float(eps_dua)

    def obj_fg(self, state: L2State) -> float:
        # g(y)=0 due to projection
        x = state.x
        val = 0.5 * jnp.sum((self.A @ x - self.b) ** 2)
        return float(val)
