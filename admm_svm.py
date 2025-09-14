import numpy as np
import logging

# -------------------------------
# Loss helper for the online tuner
# -------------------------------


def _compute_loss_from_norms(r_norm, s_norm, loss_type, w_r, w_s, clip_res):
    r_clip = np.clip(float(r_norm), clip_res[0], clip_res[1])
    s_clip = np.clip(float(s_norm), clip_res[0], clip_res[1])
    if loss_type == "balance":
        # symmetric around log||s|| = log||r||
        return float((np.log(s_clip) - np.log(r_clip)) ** 2)
    elif loss_type == "sum":
        return float(w_s * (s_clip ** 2) + w_r * (r_clip ** 2))
    elif loss_type == "":
        pass
    else:
        raise ValueError("loss_type must be 'balance' or 'sum'")


# -----------------------------------
# Online rho update (separate function)
# -----------------------------------
def online_update_rho(
    *,
    mode,                 # "finite_diff" or "analytic"
    loss_type,            # "balance" or "sum"
    alpha,                # step for u_log = log rho
    rho_bounds,           # (lo, hi)
    clip_res,             # clip for residual norms
    ulog,                 # current log-rho
    rho,                  # current rho
    # current scaled dual variable (will be rescaled if rho changes)
    u,
    r_norm, s_norm,       # norms from the *real* ADMM step at current rho
    w_r=1.0, w_s=1.0,
    # for finite differences:
    # callable(w,b,z,u,rho) -> (w,b,z,u,r_norm,s_norm,obj,acc,eps_pri,eps_dua)
    step_once_fn=None,
    # dict with keys "w","b","z" (current post-step state)
    state=None,
    fd_log_step=0.05,
    fd_steps=1
):
    """
    Returns: ulog_new, rho_new, u_rescaled, g_val, L0, L_trial
      - L0 is the loss at current (after real step)
      - L_trial is the loss at trial (only for finite_diff; else np.nan)
    """
    lo, hi = rho_bounds
    ulog = float(ulog)
    rho = float(rho)

    # L at the *current* post-step residuals
    # L0 = _compute_loss_from_norms(
    #     r_norm, s_norm, loss_type, w_r, w_s, clip_res)
    # L_trial = np.nan
    # g_val = np.nan
    # u_new = u
    # ulog_new, rho_new = ulog, rho

    if mode == "finite_diff":
        if step_once_fn is None or state is None:
            raise ValueError(
                "finite_diff mode requires step_once_fn and state={'w','b','z'}")
        lo, hi = rho_bounds

        def rollout_L(w0, b0, z0, u0, rho0, steps):
            w_t, b_t, z_t, u_t = w0.copy(), b0, z0.copy(), u0.copy()
            rN = sN = None
            for _ in range(steps):
                (w_t, b_t, z_t, u_t,
                 rN, sN, _obj_t, _acc_t, _eps_pri_t, _eps_dua_t) = step_once_fn(w_t, b_t, z_t, u_t, rho0)
            return _compute_loss_from_norms(rN, sN, loss_type, w_r, w_s, clip_res)

        # Branch from the SAME post-step state for both baseline and perturbed
        # Baseline at current rho
        L0 = rollout_L(state["w"], state["b"], state["z"], u, rho, fd_steps)

        # Try central difference if both sides are in-bounds
        u_minus = ulog - fd_log_step
        u_plus = ulog + fd_log_step
        use_central = (u_minus >= np.log(lo)) and (u_plus <= np.log(hi))

        if use_central:
            rho_minus = float(np.exp(u_minus))
            rho_plus = float(np.exp(u_plus))

            # keep y = rho*u consistent across branches
            u_m = u * (rho / rho_minus)
            u_p = u * (rho / rho_plus)

            Lm = rollout_L(state["w"], state["b"],
                           state["z"], u_m, rho_minus, fd_steps)
            Lp = rollout_L(state["w"], state["b"],
                           state["z"], u_p, rho_plus,  fd_steps)

            g_val = (Lp - Lm) / (2.0 * fd_log_step)
            L_trial = Lp  # optional, for logging
        else:
            # forward difference near bounds
            u_plus = float(np.clip(u_plus, np.log(lo), np.log(hi)))
            rho_plus = float(np.exp(u_plus))
            u_p = u * (rho / rho_plus)
            Lp = rollout_L(state["w"], state["b"],
                           state["z"], u_p, rho_plus, fd_steps)
            g_val = (Lp - L0) / fd_log_step
            L_trial = Lp

        # Optional: smooth/clip gradient for stability
        # g_val = 0.9 * g_prev + 0.1 * g_val   # if you keep a running g_prev
        # g_val = np.clip(g_val, -5.0, 5.0)

        # Gradient step in log-rho with projection
        ulog_new = float(np.clip(ulog - alpha * g_val, np.log(lo), np.log(hi)))
        rho_new = float(np.exp(ulog_new))
        u_new = u * (rho / rho_new)

    elif mode == "analytic":
        # L at the *current* post-step residuals
        L0 = _compute_loss_from_norms(
            r_norm, s_norm, loss_type, w_r, w_s, clip_res)
        L_trial = np.nan
        g_val = np.nan
        u_new = u
        ulog_new, rho_new = ulog, rho

        r_clip = np.clip(float(r_norm), clip_res[0], clip_res[1])
        s_clip = np.clip(float(s_norm), clip_res[0], clip_res[1])
        if loss_type == "balance":
            g_val = 2.0 * (np.log(s_clip) - np.log(r_clip))
        elif loss_type == "sum":
            num = w_s * (s_clip**2) - w_r * (r_clip**2)
            den = w_s * (s_clip**2) + w_r * (r_clip**2) + 1e-12
            g_val = 2.0 * (num / den)
        else:
            raise ValueError("loss_type must be 'balance' or 'sum'")

        ulog_new = float(np.clip(ulog - alpha * g_val, np.log(lo), np.log(hi)))
        rho_new = float(np.exp(ulog_new))
        u_new = u * (rho / rho_new)
    else:
        raise ValueError("mode must be 'finite_diff' or 'analytic'")

    return ulog_new, rho_new, u_new, float(g_val), float(L0), float(L_trial)


def admm_svm(
    X, y_cls, C=1.0,
    rho0=1.0,
    max_iter=500,
    abs_tol=1e-3,
    rel_tol=1e-2,
    online=True,
    online_mode="analytic",     # "finite_diff" (new) or "analytic"
    loss_type="balance",          # "balance" or "sum"
    # step for OGD in log-rho
    alpha=0.25,
    w_r=1.0, w_s=1.0,             # weights for "sum" loss
    rho_bounds=(1e-4, 1e4),       # projection bounds for rho
    clip_res=(1e-12, 1e12),       # clip norms for stability in logs
    fd_log_step=0.05,
    fd_steps=1,
    return_history=True,
    verbose=False,
    seed=None,
):
    """
    Train a binary linear SVM with ADMM (hinge loss, primal) and online tuning of rho.

    Minimize: 0.5 * ||w||^2 + C * sum_i max(0, 1 - y_i (x_i^T w + b))
    Split:    z = 1 - D(X w + b e), with D = diag(y), e = ones

    ADMM (scaled):
      x^{k+1} = argmin_x 0.5||w||^2 + (rho/2)||A x + z^k - 1 + u^k||^2
      z^{k+1} = prox_{(1/rho) * C * hinge}( 1 - A x^{k+1} - u^k )
      u^{k+1} = u^k + r^{k+1},  r^{k+1} = A x^{k+1} + z^{k+1} - 1
      s^{k+1} = rho * A^T (z^{k+1} - z^k)

    Online rho (log-space u = log rho):
      (A) balance loss: g_t = 2 (log ||s|| - log ||r||),  u <- u - alpha * g_t
      (B) sum loss:     g_t = 2 w_s ||s||^2 - 2 w_r ||r||^2,  u <- u - alpha * g_t
    """
    rng = np.random.default_rng(seed)

    X = np.asarray(X, float)
    y_cls = np.asarray(y_cls, float).reshape(-1)
    assert set(np.unique(y_cls)).issubset({-1.0, 1.0}), "labels must be ±1"
    n, d = X.shape
    e = np.ones(n)

    # constants used in the (w,b)-linear system
    XTX = X.T @ X                       # d x d
    Xe = X.T @ e                       # d
    n1 = float(n)                      # scalar

    # variables
    w = np.zeros(d)
    b = 0.0
    z = np.zeros(n)
    u = np.zeros(n)                     # scaled dual variable
    rho = float(rho0)
    ulog = np.log(rho)

    # History
    # hist = dict(r=[], s=[], rho=[], obj=[], acc=[])
    hist = dict(r=[], s=[], rho=[], obj=[], acc=[],
                eps_pri=[], eps_dua=[], g=[], L=[], L_trial=[])

    # Helper: helper for argmin z with parameter 1/rho
    # argmin_z(v) = piecewise:
    #   v               if v <= 0
    #   0               if 0 < v < C/rho
    #   v - C/rho       if v >= C/rho
    def z_helper(v, lam):
        out = v.copy()
        mask1 = (v <= 0)
        mask2 = (v >= lam)
        out[~mask1 & ~mask2] = 0.0
        out[mask2] = v[mask2] - lam
        return out

    # objective for monitoring
    def objective(w, b):
        margins = y_cls * (X @ w + b)
        hinge = np.maximum(0.0, 1.0 - margins)
        return 0.5 * np.dot(w, w) + C * np.sum(hinge)

    def accuracy(w, b):
        pred = np.sign(X @ w + b)
        return np.mean(pred == y_cls)

    # one ADMM step at a given rho (closure used by the online updater)
    def _one_step(w_in, b_in, z_in, u_in, rho_in):
        # x-update: solve ( (1/rho)I + X^T X   X^T e ; e^T X   n ) [w;b] = - [ X^T(D^T q) ; y^T q ] ---------------
        # with q = z - 1 + u, and D^T q = y ⊙ q,  y^T q = sum(y ⊙ q)
        q = z - e + u_in
        yq = y_cls * q
        rhs_top = - (X.T @ yq)                     # d
        rhs_bot = - float(y_cls @ q)               # scalar

        # create block (d+1)x(d+1)
        K11 = XTX + (1.0 / rho_in) * np.eye(d)
        K12 = Xe
        K21 = Xe.T
        K22 = n1

        # solve for [w;b]
        # use block assembly (small extra memory)
        K = np.empty((d + 1, d + 1), float)
        K[:d, :d] = K11
        K[:d, d] = K12
        K[d, :d] = K21
        K[d, d] = K22
        rhs = np.empty(d + 1, float)
        rhs[:d] = rhs_top
        rhs[d] = rhs_bot

        sol = np.linalg.solve(K, rhs)
        w_new = sol[:d]
        b_new = sol[d]

        # z-update: prox of hinge at v = 1 - A x^{k+1} - u^k -----------
        Ax = y_cls * (X @ w_new + b_new)                 # = D(Xw + b e)
        v = 1.0 - Ax - u_in
        z_prev = z_in
        z_new = z_helper(v, lam=C / rho_in)

        # dual update & residuals --------------------------------
        r_vec = Ax + z_new - 1.0                         # primal residual (n)
        u_new = u + r_vec

        # dual residual s = rho * A^T (z - z_prev) -> vector in R^{d+1}
        zd = (z_new - z_prev)
        s_w = rho_in * (X.T @ (y_cls * zd))         # d
        s_b = rho_in * float(y_cls @ zd)            # 1
        s_vec = np.concatenate([s_w, [s_b]])

        # norms
        r_norm = np.linalg.norm(r_vec)
        s_norm = np.linalg.norm(s_vec)

        obj = objective(w_new, b_new)
        acc = accuracy(w_new, b_new)

        # stopping (Boyd et al. style) --------------------------------
        # eps_pri = sqrt(n)*abs_tol + rel_tol*max(||Ax||, ||z||, ||1||)
        # eps_dua = sqrt(d+1)*abs_tol + rel_tol*||A^T u||   (scaled form)
        Ax_norm = np.linalg.norm(Ax)
        z_norm = np.linalg.norm(z)
        c_norm = np.sqrt(n1)
        eps_pri = np.sqrt(n1) * abs_tol + rel_tol * \
            max(Ax_norm, z_norm, c_norm)

        Atu = np.concatenate([X.T @ (y_cls * u), [float(y_cls @ u)]])
        eps_dua = np.sqrt(d + 1) * abs_tol + rel_tol * \
            np.linalg.norm(Atu)

        return w_new, b_new, z_new, u_new, r_norm, s_norm, obj, acc, eps_pri, eps_dua

    # ADMM loop
    for k in range(max_iter):
        w, b, z, u, r_norm, s_norm, obj, acc, eps_pri, eps_dua = _one_step(
            w, b, z, u, rho)
        # Record
        if return_history:
            hist["r"].append(r_norm)
            hist["s"].append(s_norm)
            hist["rho"].append(rho)
            hist["obj"].append(objective(w, b))
            hist["acc"].append(accuracy(w, b))
            hist["eps_pri"].append(eps_pri)
            hist["eps_dua"].append(eps_dua)

        if verbose and (k % 25 == 0 or k == max_iter - 1):
            # print(
            #     f"k={k:4d}  obj={hist['obj'][-1]:.6f}  ||r||={r_norm:.3e}  ||s||={s_norm:.3e}  rho={rho:.3e}")
            logging.info(
                f"k={k:4d}  obj={hist['obj'][-1]:.6f}  ||r||={r_norm:.3e}  ||s||={s_norm:.3e}  rho={rho:.3e}")

        if r_norm <= eps_pri and s_norm <= eps_dua:
            if verbose:
                # print(
                #     f"Converged at k={k}: ||r||={r_norm:.3e} <= {eps_pri:.3e}, ||s||={s_norm:.3e} <= {eps_dua:.3e}")
                logging.info(
                    f"Converged at k={k}: ||r||={r_norm:.3e} <= {eps_pri:.3e}, ||s||={s_norm:.3e} <= {eps_dua:.3e}")
            break

        # online rho update (in log-space) -----------------------------
        if online:
            ulog, rho, u, g_val, L0, Lp = online_update_rho(
                mode=online_mode,
                loss_type=loss_type,
                alpha=alpha,
                rho_bounds=rho_bounds,
                clip_res=clip_res,
                ulog=ulog,
                rho=rho,
                u=u,
                r_norm=r_norm,
                s_norm=s_norm,
                w_r=w_r, w_s=w_s,
                step_once_fn=_one_step,
                state={"w": w, "b": b, "z": z},
                fd_log_step=fd_log_step,
                fd_steps=fd_steps,
            )
            if return_history:
                hist["g"].append(float(g_val))
                hist["L"].append(float(L0))
                hist["L_trial"].append(float(Lp))

    out = dict(w=w, b=b, rho=rho, iters=k + 1)
    if return_history:
        out["history"] = hist
    return out
