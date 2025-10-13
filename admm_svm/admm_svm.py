from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import numpy as np
import logging
import re

# -------------------------------
# Loss helper for the online tuner
# -------------------------------


def _compute_loss_from_norms(r_norm, s_norm, loss_type, w_r, w_s, clip_res):
    r = np.clip(float(r_norm), clip_res[0], clip_res[1])
    s = np.clip(float(s_norm), clip_res[0], clip_res[1])
    if loss_type == "balance":
        # log-ratio imbalance
        return float((np.log(s) - np.log(r))**2)
    elif loss_type == "sum":
        # USE LOG-SUM, not raw sum
        return float(np.log(w_s * (s**2) + w_r * (r**2) + 1e-12))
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
                 rN, sN, _obj_t, _acc_t, _eps_pri_t, _eps_dua_t, _obj_fg_t) = step_once_fn(w_t, b_t, z_t, u_t, rho0)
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

        # ----- DIRECTION GUARD (only needed for "sum") -----
        if loss_type == "sum":
            # analytic, normalized direction has the correct orientation
            r2 = float(r_norm * r_norm)
            s2 = float(s_norm * s_norm)
            g_an = 2.0 * (w_s * s2 - w_r * r2) / (w_s * s2 + w_r * r2 + 1e-12)
            # keep FD magnitude but force the sign to match analytic
            g_val = np.sign(g_an) * min(abs(g_val), 2.0)
        # -----------------------------------------------------------------

        # Optional: smooth/clip gradient for stability
        # g_val = 0.9 * g_prev + 0.1 * g_val   # if you keep a running g_prev
        # g_val = np.clip(g_val, -5.0, 5.0)

        # Gradient step in log-rho with projection
        ulog_new = float(np.clip(ulog - alpha * g_val, np.log(lo), np.log(hi)))
        rho_new = float(np.exp(ulog_new))
        u_new = u * (rho / rho_new)
        # # ======== COMMON POST-BRANCH: apply capped step in log-rho, rescale u ========
        # alpha_eff = alpha
        # gamma = 1.5                         # at most ×/÷1.5 per iteration
        # du = -alpha_eff * g_val             # step in log-space
        # du = float(np.clip(du, np.log(1/gamma), np.log(gamma)))

        # ulog_new = float(np.clip(ulog + du, np.log(lo), np.log(hi)))
        # rho_new = float(np.exp(ulog_new))

        # rescale scaled dual so y = rho * u stays constant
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
    fd_log_step=0.01,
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
                eps_pri=[], eps_dua=[], g=[], L=[], L_trial=[], obj_fg=[])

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
        q = z_in - e + u_in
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
        u_new = u_in + r_vec

        # dual residual s = rho * A^T (z - z_prev) -> vector in R^{d+1}
        zd = (z_new - z_prev)
        s_w = rho_in * (X.T @ (y_cls * zd))         # d
        s_b = rho_in * float(y_cls @ zd)            # 1
        s_vec = np.concatenate([s_w, [s_b]])

        # norms
        r_norm = np.linalg.norm(r_vec)
        s_norm = np.linalg.norm(s_vec)

        obj = objective(w_new, b_new)   # add objective = f(x) + g(z)
        f_val = 0.5 * np.dot(w_new, w_new)
        # g(z) = C * sum max(0, z)
        g_val = C * np.sum(np.maximum(0.0, z_new))
        obj_fg = f_val + g_val  # <= this is what you'll plot
        acc = accuracy(w_new, b_new)

        # stopping (Boyd et al. style) --------------------------------
        # eps_pri = sqrt(n)*abs_tol + rel_tol*max(||Ax||, ||z||, ||1||)
        # eps_dua = sqrt(d+1)*abs_tol + rel_tol*||A^T u||   (scaled form)
        Ax_norm = np.linalg.norm(Ax)
        z_norm = np.linalg.norm(z_new)
        c_norm = np.sqrt(n1)
        eps_pri = np.sqrt(n1) * abs_tol + rel_tol * \
            max(Ax_norm, z_norm, c_norm)

        Atu = np.concatenate([X.T @ (y_cls * u_new), [float(y_cls @ u_new)]])
        eps_dua = np.sqrt(d + 1) * abs_tol + rel_tol * \
            np.linalg.norm(Atu)

        return w_new, b_new, z_new, u_new, r_norm, s_norm, obj, acc, eps_pri, eps_dua, obj_fg

    # ADMM loop
    for k in range(max_iter):
        w, b, z, u, r_norm, s_norm, obj, acc, eps_pri, eps_dua, obj_fg = _one_step(
            w, b, z, u, rho)
        # Record
        if return_history:
            hist["r"].append(r_norm)
            hist["s"].append(s_norm)
            hist["rho"].append(rho)
            hist["obj"].append(obj)
            hist["acc"].append(acc)
            hist["eps_pri"].append(eps_pri)
            hist["eps_dua"].append(eps_dua)
            hist["obj_fg"].append(obj_fg)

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


# ------------------------------- Data generator -------------------------------


def make_linear_svm_data(n=200, d=20, seed=None, sep=1.0, flip_y=0.0):
    """
    Create a reasonably separable binary linear dataset:
      - two Gaussian blobs with opposite labels ±1
      - 'sep' controls the class means' separation along a random unit vector
      - 'flip_y' randomly flips that fraction of labels
    """
    rng = np.random.default_rng(seed)
    w_true = rng.normal(size=d)
    w_true = w_true / (np.linalg.norm(w_true) + 1e-12)

    mu_pos = +0.5 * sep * w_true
    mu_neg = -0.5 * sep * w_true

    X_pos = rng.normal(loc=mu_pos, scale=1.0, size=(n//2, d))
    X_neg = rng.normal(loc=mu_neg, scale=1.0, size=(n - n//2, d))
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(n//2), -np.ones(n - n//2)])

    # Flip labels
    if flip_y > 0:
        m = int(flip_y * n)
        idx = rng.choice(n, size=m, replace=False)
        y[idx] *= -1.0

    return X, y

# -------------------------- One trial / all methods ---------------------------


def plot_obj_and_constraint_one_run(history, title=None):
    root_dir = "svm_admm_runs_constraint_violation"
    iters = np.arange(1, len(history["obj"]) + 1)

    fig, ax1 = plt.subplots()  # single plot, two y-axes
    ax1.plot(iters, history["obj"], label="Objective")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Objective")
    ax1.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    ax2 = ax1.twinx()
    ax2.plot(iters, history["r"], linestyle="--",
             label="Constraint violation (||r||)")
    ax2.set_ylabel("Constraint violation (||r||)")
    ax2.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    # Build a single legend
    lines, labels = [], []
    for ax in (ax1, ax2):
        L = ax.get_lines()
        lines += L
        labels += [l.get_label() for l in L]
    fig.legend(lines, labels, loc="upper right")

    if title:
        plt.title(title)
    plt.tight_layout()
    # print(title)
    safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', title).strip('_')
    plt.savefig(os.path.join(root_dir, f"{safe_name}.png"), dpi=160)


def plot_constraint_with_variance(histories, label, title):
    """
    histories: list of history dicts (from multiple runs of the same method)
    label: method name
    title: plot title and base for filename
    """
    root_dir = "svm_admm_runs_constraint_violation_corrected_obj"
    os.makedirs(root_dir, exist_ok=True)

    # Align runs to the shortest common length across both series
    min_len = min(min(len(h["constraint"]), len(h["obj_fg"]))
                  for h in histories)
    cons_data = np.array([h["constraint"][:min_len]
                         for h in histories])  # (runs, iters)
    obj_data = np.array([h["obj_fg"][:min_len]
                        for h in histories])  # (runs, iters)

    cons_mean = cons_data.mean(axis=0)
    cons_std = cons_data.std(axis=0)
    obj_mean = obj_data.mean(axis=0)
    obj_std = obj_data.std(axis=0)
    iters = np.arange(1, min_len + 1)

    fig, ax1 = plt.subplots()

    # Constraint (left axis)
    line1, = ax1.plot(iters, cons_mean, label=f"{label} constraint (mean)")
    ax1.fill_between(iters, cons_mean - cons_std,
                     cons_mean + cons_std, alpha=0.2)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Constraint violation ||r||")
    ax1.tick_params(axis='y', labelcolor="tab:blue")

    # Objective (right axis)
    ax2 = ax1.twinx()
    line2, = ax2.plot(iters, obj_mean, color="tab:orange", linestyle="--",
                      label=f"{label} objective (mean)")
    ax2.fill_between(iters, obj_mean - obj_std, obj_mean +
                     obj_std, color="tab:orange", alpha=0.15)
    ax2.set_ylabel("Objective", color="tab:orange", )
    ax2.tick_params(axis='y', labelcolor="tab:orange")

    # Legend across both axes
    fig.legend([line1, line2], [line1.get_label(),
               line2.get_label()], loc="upper right", bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)

    plt.title(title)
    plt.tight_layout()

    safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', title).strip('_')
    plt.savefig(os.path.join(root_dir, f"{safe_name}.png"), dpi=160)
    plt.clf()


def plot_rho_with_variance(histories, label, title):
    """
    histories: list of history dicts (from multiple runs of the same method)
    label: method name
    title: plot title and base for filename
    """
    root_dir = "svm_admm_runs_rho"
    os.makedirs(root_dir, exist_ok=True)

    # Align runs to the shortest common length across both series
    min_len = min(len(h["rho"]) for h in histories)
    rho_data = np.array([h["rho"][:min_len]
                         for h in histories])  # (runs, iters)

    rho_mean = rho_data.mean(axis=0)
    rho_std = rho_data.std(axis=0)
    iters = np.arange(1, min_len + 1)

    plt.plot(iters, rho_mean, label=f"{label} rho (mean)")
    plt.fill_between(iters, rho_mean - rho_std,
                     rho_mean + rho_std, alpha=0.2)
    plt.xlabel("Iteration")
    plt.ylabel("Rho")
    plt.title(title)
    plt.yscale('log')
    plt.legend()
    plt.tight_layout()

    safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', title).strip('_')
    plt.savefig(os.path.join(root_dir, f"{safe_name}.png"), dpi=160)
    plt.clf()


def plot_rho_mean_band(
    # dict: method -> list of 1D arrays/lists (rho histories)
    rho,
    # iterable of (method_name, anything) to control order/labels
    methods,
    title="Rho trajectories: mean ± spread",
    outdir="svm_admm_runs_rho",
    align="global",         # "global" (same L for all methods) or "per_method"
    spread="sem",           # "std" or "sem"
    y_log=True,
    dpi=160
):
    """
    For each method m, average rho histories across problems/runs and draw mean ± spread vs iteration.
    rho[m] is a list of histories (list/ndarray), one per problem/run.

    align="global": truncate *all* methods to the overall shortest length among all runs (fair x-axis).
    align="per_method": each method truncates to its own shortest length (lines may end at different k).
    spread: "std" for standard deviation across runs, "sem" for standard error of the mean.
    """
    os.makedirs(outdir, exist_ok=True)

    # Determine lengths
    def _lens_for_method(m):
        return [len(np.asarray(traj)) for traj in rho.get(m, []) if len(traj) > 0]

    if align not in {"global", "per_method"}:
        raise ValueError("align must be 'global' or 'per_method'.")

    if align == "global":
        # shortest length across all methods/runs
        all_lens = []
        for m, _ in methods:
            all_lens.extend(_lens_for_method(m))
        if not all_lens:
            raise ValueError("No rho trajectories found.")
        L_global = min(all_lens)

    plt.figure()
    any_plotted = False

    for m, _ in methods:
        runs = rho.get(m, [])
        if not runs:
            continue
        # convert and truncate
        arrs = [np.asarray(traj, dtype=float)
                for traj in runs if len(traj) > 0]
        if not arrs:
            continue

        if align == "global":
            L = L_global
        else:  # per_method
            L = min(len(a) for a in arrs)

        if L <= 1:
            continue

        data = np.stack([a[:L] for a in arrs], axis=0)  # shape: (num_runs, L)
        mean = data.mean(axis=0)
        if spread == "std":
            band = data.std(
                axis=0, ddof=1) if data.shape[0] > 1 else np.zeros_like(mean)
        elif spread == "sem":
            band = data.std(
                axis=0, ddof=1) / np.sqrt(data.shape[0]) if data.shape[0] > 1 else np.zeros_like(mean)
        else:
            raise ValueError("spread must be 'std' or 'sem'.")

        iters = np.arange(1, L + 1)
        plt.plot(iters, mean, label=f"{m} (n={data.shape[0]})")
        plt.fill_between(iters, mean - band, mean + band, alpha=0.2)
        any_plotted = True

    if not any_plotted:
        raise ValueError("Nothing to plot after alignment.")

    plt.xlabel("Iteration")
    plt.ylabel("Rho")
    if y_log:
        plt.yscale("log")
    plt.title(title)
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()

    safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', title).strip('_')
    outpath = os.path.join(outdir, f"{safe_name}.png")
    plt.savefig(outpath, dpi=dpi)
    plt.close()
    return outpath


def run_all_methods_one_trial(
    X, y,
    *,
    rho0=1.0,
    rho0_list=[],
    max_iter=1000,
    abs_tol=1e-3,
    rel_tol=1e-2,
    alpha=0.25,
    w_r=1.0,
    w_s=1.0,
    rho_bounds=(1e-4, 1e4),
    clip_res=(1e-12, 1e12),
    fd_log_step=0.01,
    fd_steps=1,
    seed=None,
    verbose=False,
    t=None,
    constraint_violation=True
):
    """
    Run offline + four online variants on a single (X,y).
    Returns a dict of result dicts keyed by method name.
    """
    methods = [(f"offline_{rho0_list[i]}", dict(online=False, rho0=rho0_list[i])) for i in range(len(rho0_list))]+[
        ("analytic-balance", dict(online=True,
         online_mode="analytic",    loss_type="balance")),
        ("analytic-sum",     dict(online=True,
         online_mode="analytic",    loss_type="sum")),
        ("finite_diff-balance", dict(online=True,
         online_mode="finite_diff", loss_type="balance")),
        ("finite_diff-sum",     dict(online=True,
         online_mode="finite_diff", loss_type="sum")),
    ]

    results = {}
    for name, spec in methods:
        res = admm_svm(
            X, y,
            C=1.0,
            rho0=spec.get("rho0", rho0),
            max_iter=max_iter,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            online=spec["online"],
            online_mode=spec.get("online_mode", "analytic"),
            loss_type=spec.get("loss_type", "balance"),
            alpha=alpha,
            w_r=w_r, w_s=w_s,
            rho_bounds=rho_bounds,
            clip_res=clip_res,
            fd_log_step=fd_log_step,
            fd_steps=fd_steps,
            return_history=True,
            verbose=verbose,
            seed=seed,
        )
        results[name] = res
        if constraint_violation:
            plot_obj_and_constraint_one_run(
                res["history"], title=f"Method: {name}, iters={res['iters']}, final rho={res['rho']:.3g}, dataset {t}")
    return results

# ------------------------ Multi-trial comparison harness ----------------------


def compare_admm_svm_multiple(
    *,
    num_trials=20,
    n=200,
    d=20,
    sep=2.0,        # larger => easier separation
    flip_y=0.0,     # label noise fraction
    base_seed=1,

    rho0=1.0,
    max_iter=1000,
    abs_tol=1e-3,
    rel_tol=1e-2,
    alpha=0.25,
    w_r=1.0,
    w_s=1.0,
    rho_bounds=(1e-4, 1e4),
    clip_res=(1e-12, 1e12),
    fd_log_step=0.01,
    fd_steps=1,

    outdir="svm_admm_runs_boxplot",
    show_fliers=False,
    tqdm_write_csv=False
):
    os.makedirs(outdir, exist_ok=True)
    rho0_list = [rho0 * (10**i) for i in range(-1, 3)]

    methods = [(f"offline_{rho0_list[i]}", {}) for i in range(len(rho0_list))] + [
        ("analytic-balance", {}),
        ("analytic-sum", {}),
        ("finite_diff-balance", {}),
        ("finite_diff-sum", {}),
    ]

    # Collectors
    iters = {m: [] for m, _ in methods}
    final_rho = {m: [] for m, _ in methods}
    final_obj = {m: [] for m, _ in methods}
    final_acc = {m: [] for m, _ in methods}
    success = {m: [] for m, _ in methods}
    constraint_violation = {m: [] for m, _ in methods}
    obj = {m: [] for m, _ in methods}
    rho = {m: [] for m, _ in methods}
    obj_fg = {m: [] for m, _ in methods}

    # Trials
    for t in tqdm(range(num_trials), desc="Trials"):
        seed = base_seed + t
        X, y = make_linear_svm_data(
            n=n, d=d, seed=seed, sep=sep, flip_y=flip_y)
        results = run_all_methods_one_trial(
            X, y,
            rho0_list=rho0_list,
            rho0=rho0,
            max_iter=max_iter,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            alpha=alpha,
            w_r=w_r, w_s=w_s,
            rho_bounds=rho_bounds,
            clip_res=clip_res,
            fd_log_step=fd_log_step,
            fd_steps=fd_steps,
            seed=seed,
            verbose=False, t=t,
            constraint_violation=False
        )

        # Extract per method stats
        for name, _ in methods:
            res = results[name]
            iters[name].append(int(res["iters"]))
            final_rho[name].append(float(res["rho"]))
            constraint_violation[name].append(res["history"]["r"])
            obj[name].append(res["history"]["obj"])
            rho[name].append(res["history"]["rho"])
            obj_fg[name].append(res["history"]["obj_fg"])

            # Pull objective/acc from last history entry
            hist = res.get("history", {})
            obj_arr = np.asarray(hist.get("obj", []), float)
            acc_arr = np.asarray(hist.get("acc", []), float)
            r_arr = np.asarray(hist.get("r", []), float)
            s_arr = np.asarray(hist.get("s", []), float)
            eps_pri_arr = np.asarray(hist.get("eps_pri", []), float)
            eps_dua_arr = np.asarray(hist.get("eps_dua", []), float)

            if len(obj_arr) > 0:
                final_obj[name].append(float(obj_arr[-1]))
            else:
                final_obj[name].append(np.nan)

            if len(acc_arr) > 0:
                final_acc[name].append(float(acc_arr[-1]))
            else:
                final_acc[name].append(np.nan)

            # Convergence check (Boyd-style) using last step
            if len(r_arr) > 0 and len(s_arr) > 0 and len(eps_pri_arr) > 0 and len(eps_dua_arr) > 0:
                ok = (r_arr[-1] <= eps_pri_arr[-1]
                      ) and (s_arr[-1] <= eps_dua_arr[-1])
            else:
                ok = False
            success[name].append(bool(ok))

    # ---------------------------- Save CSV ----------------------------
    # import csv
    # csv_path = os.path.join(
    #     outdir, f"svm_iterations_by_method_{num_trials}trails.csv")
    # with open(csv_path, "w", newline="") as f:
    #     writer = csv.writer(f)
    #     header = ["trial"]
    #     for m, _ in methods:
    #         header += [f"{m}__iters", f"{m}__rho",
    #                    f"{m}__obj", f"{m}__acc", f"{m}__ok"]
    #     writer.writerow(header)

    #     loop = range(num_trials)
    #     if tqdm_write_csv:
    #         loop = tqdm(loop, desc="Writing CSV")

    #     for t in loop:
    #         row = [t]
    #         for m, _ in methods:
    #             row += [
    #                 iters[m][t],
    #                 f"{final_rho[m][t]:.6g}",
    #                 f"{final_obj[m][t]:.6g}",
    #                 f"{final_acc[m][t]:.4f}",
    #                 int(success[m][t]),
    #             ]
    #         writer.writerow(row)

    # --------------------------- Box plots ----------------------------
    # Iterations to convergence
    # fig1 = plt.figure(figsize=(12, 5))
    # data_iters = [iters[m] for m, _ in methods]
    # plt.boxplot(data_iters, labels=[
    #             m for m, _ in methods], showfliers=show_fliers)
    # plt.ylabel("Iterations to convergence")
    # plt.title(f"SVM-ADMM: iterations over {num_trials} trials (n={n}, d={d})")
    # fig1.savefig(os.path.join(
    #     outdir, f"boxplot_iterations_{num_trials}trails.png"), dpi=160)
    # plt.close(fig1)

    # Final objective distribution
    # fig2 = plt.figure(figsize=(12, 5))
    # data_obj = [final_obj[m] for m, _ in methods]
    # plt.boxplot(data_obj, labels=[
    #             m for m, _ in methods], showfliers=show_fliers)
    # plt.ylabel("Final objective")
    # plt.title("Final objective across methods")
    # fig2.savefig(os.path.join(
    #     outdir, f"boxplot_objective_{num_trials}trails.png"), dpi=160)
    # plt.close(fig2)

    # print("plot rho mean band...")
    # plot_rho_mean_band(rho, methods,
    #                    title=f"Rho trajectories over {num_trials} trials (n={n}, d={d})",
    #                    outdir="svm_admm_runs_rho", align="global", spread="sem", y_log=True, dpi=160)

    # constraint violation
    for m, _ in methods:
        plot_constraint_with_variance(
            [dict(constraint=constraint_violation[m][t], obj_fg=[obj_fg[m][t][i] for i in range(len(obj_fg[m][t]))])
             for t in range(num_trials)],
            label=m,
            title=f"Constraint violation with variance over {num_trials} trials (method={m})"
        )
        # if "offline" not in m:
        #     plot_rho_with_variance(
        #         [dict(rho=rho[m][t]) for t in range(num_trials)],
        #         label=m,
        #         title=f"Rho with variance over {num_trials} trials (method={m})"
        #     )

    # --------------------------- Summary txt --------------------------
    # summary_path = os.path.join(outdir, f"summary_{num_trials}trails.txt")
    # with open(summary_path, "w") as f:
    #     f.write(
    #         f"Trials: {num_trials} | n={n}, d={d} | sep={sep} | flip_y={flip_y}\n")
    #     f.write(
    #         f"max_iter={max_iter} | abs_tol={abs_tol} | rel_tol={rel_tol}\n")
    #     f.write("="*70 + "\n")
    #     for m, _ in methods:
    #         arr_it = np.array(iters[m], float)
    #         arr_ok = np.array(success[m], bool)
    #         mean_it = float(np.mean(arr_it))
    #         med_it = float(np.median(arr_it))
    #         q1, q3 = float(np.quantile(arr_it, 0.25)), float(
    #             np.quantile(arr_it, 0.75))
    #         sr = float(np.mean(arr_ok)) * 100.0

    #         arr_obj = np.array(final_obj[m], float)
    #         mean_obj = float(np.nanmean(arr_obj))
    #         med_obj = float(np.nanmedian(arr_obj))

    #         f.write(f"{m}:\n")
    #         f.write(
    #             f"  iters: mean={mean_it:.1f}, median={med_it:.1f}, IQR=({q1:.1f},{q3:.1f})\n")
    #         f.write(f"  success rate: {sr:.1f}%\n")
    #         f.write(
    #             f"  final obj: mean={mean_obj:.3f}, median={med_obj:.3f}\n")
    #         f.write(f"  final rho: mean={np.mean(final_rho[m]):.3g}\n")
    #         f.write("-"*70 + "\n")

    # print(f"[OK] Boxplots saved in: {outdir}")
    # print(f"[OK] CSV: {csv_path}")
    # print(f"[OK] Summary: {summary_path}")

# ------------------------------- Example main --------------------------------


if __name__ == "__main__":
    compare_admm_svm_multiple(
        num_trials=50,
        n=300, d=40,
        sep=2.5,
        flip_y=0.05,
        base_seed=1,
        rho0=1.0,
        max_iter=1500,
        abs_tol=1e-3,
        rel_tol=1e-2,
        alpha=0.25,
        fd_log_step=0.02,
        fd_steps=1,
        outdir="svm_admm_runs_boxplot_10_13",
        show_fliers=False,
        tqdm_write_csv=False)
    # run_all_methods_one_trial(
    #     *make_linear_svm_data(n=300, d=40, seed=123, sep=2.5, flip_y=0.05),
    #     rho0=1.0,   max_iter=1500, abs_tol=1e-3, rel_tol=1e-2,
    #     alpha=0.25, fd_log_step=0.02, fd_steps=1,
    #     seed=123,   verbose=True
    # )
