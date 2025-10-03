import numpy as np
import matplotlib.pyplot as plt
import os
from simple_admm_online import run_admm_fixed, run_admm_online
try:
    from tqdm.auto import tqdm
except Exception:
    # Fallback: a dummy tqdm so code still runs without the package
    def tqdm(x, *args, **kwargs):
        return x


# ====================== Core ADMM pieces (unscaled dual lambda), vector rho ======================


def x_update_vec(A, b, y, rho_vec, lam):
    """
    Solve: (A^T A + diag(rho)) x = A^T b - lam + rho ⊙ y
    """
    n = A.shape[1]
    H = A.T @ A
    H = H + np.diag(rho_vec)          # diag(rho)
    rhs = A.T @ b - lam + rho_vec * y  # elementwise
    return np.linalg.solve(H, rhs)


def y_update_vec(x, rho_vec, lam, radius=1.0):
    """
    Projection onto L2 ball of v = x + lam ⊘ rho (elementwise division).
    """
    v = x + lam / (rho_vec + 1e-18)
    nrm = np.linalg.norm(v)
    if nrm <= radius:
        return v
    return (radius / (nrm + 1e-12)) * v


def lambda_update_vec(x, y, rho_vec, lam):
    """
    Unscaled dual update (elementwise): lam <- lam + rho ⊙ (x - y)
    """
    return lam + rho_vec * (x - y)

# ====================== Helpers (unchanged) ======================


def objective(A, b, x):
    r = A @ x - b
    return 0.5 * float(r @ r)


def compute_residuals_vec(x, y, rho_vec, y_prev):
    r = np.linalg.norm(x - y)                    # primal residual
    # dual residual (diag(rho)*(y - y_prev))
    s = np.linalg.norm(rho_vec * (y - y_prev))
    return r, s


def make_data(n, scale_b=1.0, seed=None):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n))
    b = scale_b * rng.random(n)
    x0 = rng.random(n)
    y0 = rng.random(n)
    lam0 = np.zeros_like(x0)
    return A, b, x0, y0, lam0


def pad_to_same_length(list_of_arrays, fill=np.nan):
    L = max(len(a) for a in list_of_arrays)
    out = []
    for a in list_of_arrays:
        if len(a) < L:
            tmp = np.full(L, fill, dtype=float)
            tmp[:len(a)] = a
            out.append(tmp)
        else:
            out.append(np.array(a, dtype=float))
    return np.vstack(out)

# ====================== Loss (same as scalar), computed from norms ======================


def _compute_loss_from_norms(r_norm, s_norm, loss_type, w_r, w_s, clip_res):
    r = float(np.clip(r_norm, clip_res[0], clip_res[1]))
    s = float(np.clip(s_norm, clip_res[0], clip_res[1]))
    if loss_type == "balance":
        return float((np.log(s) - np.log(r))**2)
    elif loss_type == "sum":
        return float(np.log(w_s * (s**2) + w_r * (r**2) + 1e-12))
    else:
        raise ValueError("loss_type must be 'balance' or 'sum'")

# ====================== Online rho tuner (vector) ======================


def online_update_rho_vec(
    *,
    loss_type,
    alpha,
    rho_bounds,
    clip_res,
    ulog_vec,     # shape (n,)
    rho_vec,      # shape (n,)
    lam,          # current unscaled dual (kept unchanged)
    r_norm, s_norm,
    w_r=1.0, w_s=1.0,
    step_once_fn=None,   # rollout function for FD
    state=None,          # {'x','y'}
    fd_log_step=0.05,
    fd_steps=1,
    guard_sum_direction=True
):
    """
    Coordinate-wise finite-difference gradient over log-rho_i.

    Returns:
      ulog_new (n,), rho_new (n,), lam_new (n,), g_vec (n,), L0 (scalar), L_trial_plus (scalar)
    """
    if step_once_fn is None or state is None:
        raise ValueError(
            "online_update_rho_vec requires step_once_fn and state={'x','y'}")

    lo, hi = rho_bounds
    u = np.array(ulog_vec, dtype=float)
    rho = np.array(rho_vec, dtype=float)

    def rollout_L(x0, y0, lam0, rho0, steps):
        x_t, y_t, lam_t = x0.copy(), y0.copy(), lam0.copy()
        rN = sN = None
        for _ in range(steps):
            (x_t, y_t, lam_t,
             rN, sN, _obj_t, _eps_pri, _eps_dua) = step_once_fn(x_t, y_t, lam_t, rho0)
        return _compute_loss_from_norms(rN, sN, loss_type, w_r, w_s, clip_res)

    # Baseline loss at current rho vector
    L0 = rollout_L(state["x"], state["y"], lam, rho, fd_steps)

    n = len(rho)
    g = np.zeros(n, dtype=float)
    Lp_record = None

    # Optional guard direction for "sum" (same sign as scalar analytic direction)
    if guard_sum_direction and loss_type == "sum":
        r2, s2 = float(r_norm*r_norm), float(s_norm*s_norm)
        g_an = 2.0 * (w_s*s2 - w_r*r2) / (w_s*s2 + w_r*r2 + 1e-12)
        desired_sign = np.sign(g_an) if g_an != 0 else 0.0
    else:
        desired_sign = 0.0

    # Coordinate-wise central (or forward) difference in log-space
    for i in range(n):
        u_minus = u[i] - fd_log_step
        u_plus = u[i] + fd_log_step
        can_central = (u_minus >= np.log(lo)) and (u_plus <= np.log(hi))
        if can_central:
            rho_m = rho.copy()
            rho_m[i] = float(np.exp(u_minus))
            rho_p = rho.copy()
            rho_p[i] = float(np.exp(u_plus))
            Lm = rollout_L(state["x"], state["y"], lam, rho_m, fd_steps)
            Lp = rollout_L(state["x"], state["y"], lam, rho_p, fd_steps)
            g_i = (Lp - Lm) / (2.0 * fd_log_step)
            if Lp_record is None:
                Lp_record = Lp  # just to log one trial
        else:
            # clamped forward difference
            u_plus = float(np.clip(u_plus, np.log(lo), np.log(hi)))
            rho_p = rho.copy()
            rho_p[i] = float(np.exp(u_plus))
            Lp = rollout_L(state["x"], state["y"], lam, rho_p, fd_steps)
            g_i = (Lp - L0) / fd_log_step
            if Lp_record is None:
                Lp_record = Lp

        # Gentle guard: keep sign consistent with global analytic direction for "sum"
        if desired_sign != 0.0:
            g_i = np.sign(g_i) * min(abs(g_i), 2.0)       # clip magnitude
            g_i = desired_sign * abs(g_i)                  # align sign

        g[i] = float(g_i)

    # Gradient step in log-rho, elementwise projection
    u_new = np.clip(u - alpha * g, np.log(lo), np.log(hi))
    rho_new = np.exp(u_new)
    lam_new = lam.copy()  # unscaled dual unchanged

    return u_new, rho_new, lam_new, g, float(L0), float(Lp_record if Lp_record is not None else np.nan)

# ====================== ADMM runs: fixed and online (vector rho) ======================


def run_admm_fixed_vec(A, b, rho_vec, max_iter=1000, abs_tol=1e-6, rel_tol=1e-4, radius=1.0,
                       x0=None, y0=None, lam0=None, use_tqdm=True):
    n = A.shape[1]
    x = np.zeros(n) if x0 is None else x0.copy()
    y = np.zeros(n) if y0 is None else y0.copy()
    lam = np.zeros(n) if lam0 is None else lam0.copy()
    rho = np.array(rho_vec, dtype=float)

    objs, Rs, Ss, Rhos = [], [], [], []

    if use_tqdm:
        iters = tqdm(range(max_iter), desc="ADMM fixed (vector ρ)",
                     leave=False, mininterval=0.1)

    for _ in iters:
        y_prev = y.copy()

        x = x_update_vec(A, b, y, rho, lam)
        y = y_update_vec(x, rho, lam, radius=radius)
        lam = lambda_update_vec(x, y, rho, lam)

        r, s = compute_residuals_vec(x, y, rho, y_prev)
        objs.append(objective(A, b, x))
        Rs.append(r)
        Ss.append(s)
        Rhos.append(rho.copy())

        eps_pri = np.sqrt(n)*abs_tol + rel_tol * \
            max(np.linalg.norm(x), np.linalg.norm(y), 1.0)
        eps_dua = np.sqrt(n)*abs_tol + rel_tol*np.linalg.norm(lam)
        if r <= eps_pri and s <= eps_dua:
            break

    return dict(
        x=x, y=y, lam=lam,
        obj=np.array(objs),
        r=np.array(Rs),
        s=np.array(Ss),
        rho=np.array(Rhos)  # shape (T, n)
    )


def run_admm_online_vec(A, b, rho0_vec, max_iter=1000, abs_tol=1e-6, rel_tol=1e-4, radius=1.0,
                        x0=None, y0=None, lam0=None,
                        loss_type="balance", alpha=0.25,
                        w_r=1.0, w_s=1.0, rho_bounds=(1e-4, 1e4), clip_res=(1e-12, 1e12),
                        fd_log_step=0.05, fd_steps=1, use_tqdm=True):
    n = A.shape[1]
    x = np.zeros(n) if x0 is None else x0.copy()
    y = np.zeros(n) if y0 is None else y0.copy()
    lam = np.zeros(n) if lam0 is None else lam0.copy()

    rho = np.array(rho0_vec, dtype=float)
    ulog = np.log(rho + 1e-18)

    objs, Rs, Ss, Rhos = [], [], [], []
    Gs, Ls, Ltrials = [], [], []

    def one_step(x_in, y_in, lam_in, rho_in_vec):
        y_prev = y_in.copy()
        x_n = x_update_vec(A, b, y_in, rho_in_vec, lam_in)
        y_n = y_update_vec(x_n, rho_in_vec, lam_in, radius=radius)
        lam_n = lambda_update_vec(x_n, y_n, rho_in_vec, lam_in)
        r_n, s_n = compute_residuals_vec(x_n, y_n, rho_in_vec, y_prev)
        obj_n = objective(A, b, x_n)
        eps_pri = np.sqrt(n)*abs_tol + rel_tol * \
            max(np.linalg.norm(x_n), np.linalg.norm(y_n), 1.0)
        eps_dua = np.sqrt(n)*abs_tol + rel_tol*np.linalg.norm(lam_n)
        return x_n, y_n, lam_n, r_n, s_n, obj_n, eps_pri, eps_dua

    if use_tqdm:
        iters = tqdm(range(max_iter), desc="ADMM online (vector ρ)",
                     leave=False, mininterval=0.1)
    for _ in iters:
        y_prev = y.copy()

        x = x_update_vec(A, b, y, rho, lam)
        y = y_update_vec(x, rho, lam, radius=radius)
        lam = lambda_update_vec(x, y, rho, lam)

        r, s = compute_residuals_vec(x, y, rho, y_prev)
        objs.append(objective(A, b, x))
        Rs.append(r)
        Ss.append(s)
        Rhos.append(rho.copy())

        eps_pri = np.sqrt(n)*abs_tol + rel_tol * \
            max(np.linalg.norm(x), np.linalg.norm(y), 1.0)
        eps_dua = np.sqrt(n)*abs_tol + rel_tol*np.linalg.norm(lam)
        if r <= eps_pri and s <= eps_dua:
            break

        # Online, coordinatewise FD in log-rho
        ulog, rho, lam, g_vec, L0, Lp_any = online_update_rho_vec(
            loss_type=loss_type, alpha=alpha,
            rho_bounds=rho_bounds, clip_res=clip_res,
            ulog_vec=ulog, rho_vec=rho, lam=lam,
            r_norm=r, s_norm=s, w_r=w_r, w_s=w_s,
            step_once_fn=one_step, state={"x": x, "y": y},
            fd_log_step=fd_log_step, fd_steps=fd_steps,
            guard_sum_direction=True
        )
        # Track aggregate gradient magnitude to plot
        Gs.append(float(np.linalg.norm(g_vec)))
        Ls.append(L0)
        Ltrials.append(Lp_any)

    return dict(
        x=x, y=y, lam=lam,
        obj=np.array(objs),
        r=np.array(Rs),
        s=np.array(Ss),
        rho=np.array(Rhos),   # shape (T, n)
        g=np.array(Gs),
        L=np.array(Ls),
        L_trial=np.array(Ltrials)
    )

# ====================== Simple harness to compare scalar vs vector ======================


def compare_scalar_vs_vector(
    n=100,
    radius=1.0,
    rho_fixed_scalar=1.0,
    rho0_vec_init=1.0,
    max_iter=1500,
    alpha=0.25,
    fd_log_step=0.05,
    fd_steps=1,
    seed=123,
    outdir="admm_results_vec"
):
    os.makedirs(outdir, exist_ok=True)
    A, b, x0, y0, lam0 = make_data(n, scale_b=10.0, seed=seed)

    # Scalar baselines (your originals)
    def run_admm_fixed_scalar(A, b, rho, **kw):
        return run_admm_fixed_vec(A, b, rho_vec=rho*np.ones(A.shape[1]), **kw)

    def run_admm_online_scalar(A, b, rho0, **kw):
        return run_admm_online_vec(A, b, rho0_vec=rho0*np.ones(A.shape[1]), **kw)

    results = {}
    print("Running ADMM with scalar and vector rho...")
    print("sclar-fixed...")
    results["scalar-fixed"] = run_admm_fixed_scalar(
        A, b, rho=rho_fixed_scalar, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0
    )
    print("scalar-online-balance...")
    results["scalar-online-balance"] = run_admm_online_scalar(
        A, b, rho0=rho_fixed_scalar, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0,
        loss_type="balance", alpha=alpha,
        fd_log_step=fd_log_step, fd_steps=fd_steps
    )

    # Vector versions
    print("vector-fixed...")
    rho0_vec = rho0_vec_init * np.ones(n, dtype=float)
    results["vector-fixed"] = run_admm_fixed_vec(
        A, b, rho_vec=rho0_vec, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0
    )
    print("vector-online-balance...")
    results["vector-online-balance"] = run_admm_online_vec(
        A, b, rho0_vec=rho0_vec, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0,
        loss_type="balance", alpha=alpha,
        fd_log_step=fd_log_step, fd_steps=fd_steps
    )
    print("vector-online-sum...")
    results["vector-online-sum"] = run_admm_online_vec(
        A, b, rho0_vec=rho0_vec, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0,
        loss_type="sum", alpha=alpha,
        fd_log_step=fd_log_step, fd_steps=fd_steps
    )

    # Logging
    log_path = os.path.join(outdir, "run_log_vec.txt")
    with open(log_path, "w") as f:
        f.write(f"ADMM vector-rho runs (n={n}, seed={seed})\n")
        f.write("="*60 + "\n\n")
        for name, res in results.items():
            num_iters = len(res["obj"])
            final_obj = res["obj"][-1]
            f.write(f"Method: {name}\n")
            f.write(f"  Iterations: {num_iters}\n")
            f.write(f"  Final objective: {final_obj:.6f}\n")
            if res["rho"].ndim == 1:
                f.write(f"  Final rho (scalar): {res['rho'][-1]:.6f}\n")
            else:
                f.write(f"  Final rho stats (vec): min {res['rho'][-1].min():.3e}, "
                        f"median {np.median(res['rho'][-1]):.3e}, max {res['rho'][-1].max():.3e}\n")
            f.write("\n" + "-"*60 + "\n")
    print("Run details logged to:", log_path)

    # Plots
    # 1) Objective vs iteration
    fig1 = plt.figure()
    for name, res in results.items():
        plt.semilogy(res["obj"] + 1e-18, label=name)
    plt.xlabel("iteration")
    plt.ylabel("objective")
    plt.title("Objective vs iteration (scalar vs vector rho)")
    plt.legend()
    fig1.savefig(os.path.join(outdir, "objective_vec.png"), dpi=160)
    plt.close(fig1)

    # 2) Primal residual vs iteration
    fig2 = plt.figure()
    for name, res in results.items():
        plt.semilogy(res["r"] + 1e-18, label=name)
    plt.xlabel("iteration")
    plt.ylabel("||x - y||")
    plt.title("Primal residual (scalar vs vector rho)")
    plt.legend()
    fig2.savefig(os.path.join(outdir, "primal_vec.png"), dpi=160)
    plt.close(fig2)

    # 3) Dual residual vs iteration
    fig3 = plt.figure()
    for name, res in results.items():
        plt.semilogy(res["s"] + 1e-18, label=name)
    plt.xlabel("iteration")
    plt.ylabel("||rho ⊙ (y - y_prev)||")
    plt.title("Dual residual (scalar vs vector rho)")
    plt.legend()
    fig3.savefig(os.path.join(outdir, "dual_vec.png"), dpi=160)
    plt.close(fig3)


if __name__ == "__main__":
    outdir = "admm_results_vector_rho"
    compare_scalar_vs_vector(
        n=100,
        radius=10.0,
        rho_fixed_scalar=1.0,
        rho0_vec_init=1.0,
        max_iter=1500,
        alpha=0.25,
        fd_log_step=0.05,
        fd_steps=1,
        seed=1,
        outdir=outdir,
    )
    print("Saved plots to:", outdir)
    print("Done.")
