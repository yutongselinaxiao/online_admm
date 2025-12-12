
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import re

# this is for solving the initial problem for admm
# min 1/2 ||Ax - b||_2^2  s.t.  I(||x||_2 <= 1)
# plot constraint violation

# ====================== Core ADMM pieces (unscaled dual lambda) ======================


def x_update(A, b, y, rho, lam):
    # (A^T A + rho I) x = A^T b + rho y - lam
    return np.linalg.solve(A.T @ A + rho * np.eye(A.shape[1]), A.T @ b - lam + rho * y)


def y_update(x, rho, lam, radius=1.0):
    # Projection onto L2 ball of radius R of v = x + lam/rho
    v = x + lam / rho
    nrm = np.linalg.norm(v)
    if nrm <= radius:
        return v
    return (radius / (nrm + 1e-12)) * v


def lambda_update(x, y, rho, lam):
    # Unscaled dual update: lambda <- lambda + rho (x - y)
    return lam + rho * (x - y)

# ====================== Helpers ======================


def objective(A, b, x):
    r = A @ x - b
    return 0.5 * float(r @ r)


def compute_residuals(x, y, rho, y_prev):
    r = np.linalg.norm(x - y)                 # primal residual
    s = np.linalg.norm(rho * (y - y_prev))    # dual residual
    return r, s


def make_data(n, scale_b=1.0, seed=None):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n))
    b = scale_b * rng.random(n)
    x0 = rng.random(n)
    y0 = rng.random(n)
    lam0 = np.zeros_like(x0)
    return A, b, x0, y0, lam0


# def pad_to_same_length(list_of_arrays, fill=np.nan):
#     L = max(len(a) for a in list_of_arrays)
#     out = []
#     for a in list_of_arrays:
#         if len(a) < L:
#             tmp = np.full(L, fill, dtype=float)
#             tmp[:len(a)] = a
#             out.append(tmp)
#         else:
#             out.append(np.array(a, dtype=float))
#     return np.vstack(out)

# ====================== Online rho tuner ======================


# def compute_loss_from_norms(r_norm, s_norm, loss_type, w_r, w_s, clip_res):
#     r = float(np.clip(r_norm, clip_res[0], clip_res[1]))
#     s = float(np.clip(s_norm, clip_res[0], clip_res[1]))
#     if loss_type == "balance":
#         # log-ratio imbalance
#         return float((np.log(s) - np.log(r))**2)
#     elif loss_type == "sum":
#         # log of weighted sum of squares
#         return float(np.log(w_s * (s**2) + w_r * (r**2) + 1e-12))
#     else:
#         raise ValueError("loss_type must be 'balance' or 'sum'")


def _compute_loss_from_norms(r_norm, s_norm, loss_type, w_r, w_s, clip_res):
    r = float(np.clip(r_norm, clip_res[0], clip_res[1]))
    s = float(np.clip(s_norm, clip_res[0], clip_res[1]))
    if loss_type == "balance":
        # log-ratio imbalance
        return float((np.log(s) - np.log(r))**2)
    elif loss_type == "sum":
        # log of weighted sum of squares
        return float(np.log(w_s * (s**2) + w_r * (r**2) + 1e-12))
    else:
        raise ValueError("loss_type must be 'balance' or 'sum'")


def online_update_rho(
    *, mode, loss_type, alpha, rho_bounds, clip_res,
    ulog, rho, lam, r_norm, s_norm,
    w_r=1.0, w_s=1.0,
    # for finite differences:
    # callable(x, y, lam, rho) -> (x_new, y_new, lam_new, r_norm, s_norm, obj, eps_pri, eps_dua)
    step_once_fn=None,
    # dict with keys "x","y" (current post-step state)
    state=None,
    fd_log_step=0.05,
    fd_steps=1
):
    """
    Returns: ulog_new, rho_new, lam_new, g_val, L0, L_trial
      NOTE: lam (unscaled) does NOT need rescaling when rho changes.
    """
    lo, hi = rho_bounds
    ulog = float(ulog)
    rho = float(rho)

    if mode == "finite_diff":
        # print("NP")
        # print("ulog:", ulog)
        # print("rho:", rho)
        if step_once_fn is None or state is None:
            raise ValueError(
                "finite_diff mode requires step_once_fn and state={'x','y'}")

        def rollout_L(x0, y0, lam0, rho0, steps):
            x_t, y_t, lam_t = x0.copy(), y0.copy(), lam0.copy()
            rN = sN = None
            for _ in range(steps):
                (x_t, y_t, lam_t,
                 rN, sN, _obj_t, _eps_pri, _eps_dua) = step_once_fn(x_t, y_t, lam_t, rho0)
            # print("start at x0:", x0, "y0:", y0, "lam0:", lam0, "rho0:", rho0)
            # print("steps:", steps)
            # print("moved to xN:", x_t, "yN:", y_t, "lamN:", lam_t)
            # print("rollout_L at rho:", rho0, "gives rN:", rN, "sN:", sN)
            return _compute_loss_from_norms(rN, sN, loss_type, w_r, w_s, clip_res)

        # Baseline at current rho
        L0 = rollout_L(state["x"], state["y"], lam, rho, fd_steps)

        # Try central diff if both sides in-bounds
        u_minus = ulog - fd_log_step
        u_plus = ulog + fd_log_step
        use_central = (u_minus >= np.log(lo)) and (u_plus <= np.log(hi))
        # print("use_central:", use_central, "u_minus:", u_minus,
        #       "u_plus:", u_plus, "u_lo:", np.log(lo), "u_hi:", np.log(hi))

        if use_central:
            rho_m = float(np.exp(u_minus))
            rho_p = float(np.exp(u_plus))
            # print("rho_m:", rho_m, "rho_p:", rho_p)
            # Keep lam (unscaled dual) unchanged across branches (keeps y unchanged)
            Lm = rollout_L(state["x"], state["y"], lam, rho_m, fd_steps)
            Lp = rollout_L(state["x"], state["y"], lam, rho_p, fd_steps)
            # print("use centrail, Lm:", Lm, "Lp:", Lp)
            g_val = (Lp - Lm) / (2.0 * fd_log_step)
            L_trial = Lp
        else:
            # print("did not use central")
            u_plus = float(np.clip(u_plus, np.log(lo), np.log(hi)))
            # print("u_plus clipped:", u_plus)
            rho_p = float(np.exp(u_plus))
            # print("rho_p:", rho_p)
            Lp = rollout_L(state["x"], state["y"], lam, rho_p, fd_steps)
            # print("L0:", L0, "Lp:", Lp)
            g_val = (Lp - L0) / fd_log_step
            L_trial = Lp

        # Direction guard (only for "sum") to ensure sign matches analytic direction
        if loss_type == "sum":
            r2, s2 = float(r_norm*r_norm), float(s_norm*s_norm)
            g_an = 2.0 * (w_s*s2 - w_r*r2) / (w_s*s2 + w_r*r2 + 1e-12)
            g_val = np.sign(g_an) * min(abs(g_val), 2.0)

        # print(f"FD grad: {g_val}")
        # Gradient step in log-rho with projection
        ulog_new = float(np.clip(ulog - alpha * g_val, np.log(lo), np.log(hi)))
        rho_new = float(np.exp(ulog_new))
        lam_new = lam.copy()  # keep unscaled dual the same
        L0_out = L0

    elif mode == "analytic":
        L0_out = _compute_loss_from_norms(
            r_norm, s_norm, loss_type, w_r, w_s, clip_res)
        L_trial = np.nan
        r_clip = float(np.clip(r_norm, clip_res[0], clip_res[1]))
        s_clip = float(np.clip(s_norm, clip_res[0], clip_res[1]))
        if loss_type == "balance":
            g_val = 2.0 * (np.log(s_clip) - np.log(r_clip))
        elif loss_type == "sum":
            num = w_s*(s_clip**2) - w_r*(r_clip**2)
            den = w_s*(s_clip**2) + w_r*(r_clip**2) + 1e-12
            g_val = 2.0 * (num / den)
        else:
            raise ValueError("loss_type must be 'balance' or 'sum'")

        # print(f"Analytic grad: {g_val}")
        ulog_new = float(np.clip(ulog - alpha * g_val, np.log(lo), np.log(hi)))
        rho_new = float(np.exp(ulog_new))
        lam_new = lam.copy()  # keep unscaled dual the same
    else:
        raise ValueError("mode must be 'finite_diff' or 'analytic'")

    return ulog_new, rho_new, lam_new, float(g_val), float(L0_out), float(L_trial if mode == 'finite_diff' else np.nan)

# ====================== ADMM runs: offline (fixed rho) and online ======================


# def run_admm_single(A, b, n, rho, max_iter=100, tol=1e-4):
#     # Randomize problem and initialization per run
#     # A = np.random.rand(n, n)
#     # b = np.random.rand(n)
#     x = np.random.rand(n)
#     y = np.random.rand(n)
#     lam = np.zeros_like(x)

#     residuals = []
#     objectives = []

#     for i in range(max_iter):
#         y_prev = y.copy()

#         # ADMM updates
#         x = x_update(A, b, y, rho, lam)
#         y = y_update(x, rho, lam)
#         lam = lambda_update(x, y, rho, lam)

#         # residuals and objective
#         r = np.linalg.norm(x - y)
#         s = np.linalg.norm(rho * (y - y_prev))
#         obj = 0.5 * np.linalg.norm(A @ x - b)**2

#         residuals.append((r, s))
#         objectives.append(obj)

#         if r < tol and s < tol:
#             break

#     # return x, y, lam, np.array(objectives), np.array(residuals)
#     return dict(x=x, y=y, lam=lam,
#                 obj=np.array(objectives), r=np.array([r for r, s in residuals]),
#                 s=np.array([s for r, s in residuals]), rho=np.full(len(objectives), rho))


# def run_admm_fixed(A, b, rho, max_iter=1000, abs_tol=1e-6, rel_tol=1e-4, radius=1.0,
#                    x0=None, y0=None, lam0=None):
#     n = A.shape[1]
#     x = np.zeros(n) if x0 is None else x0.copy()
#     y = np.zeros(n) if y0 is None else y0.copy()
#     lam = np.zeros(n) if lam0 is None else lam0.copy()

#     objs, Rs, Ss, Rhos = [], [], [], []
#     iters = 0
#     for _ in range(max_iter):
#         iters += 1
#         y_prev = y.copy()

#         # ADMM updates
#         x = x_update(A, b, y, rho, lam)
#         y = y_update(x, rho, lam, radius=radius)
#         lam = lambda_update(x, y, rho, lam)

#         # residuals & objective
#         r, s = compute_residuals(x, y, rho, y_prev)
#         objs.append(objective(A, b, x))
#         Rs.append(r)
#         Ss.append(s)
#         Rhos.append(rho)

#         eps_pri = np.sqrt(n)*abs_tol + rel_tol * \
#             max(np.linalg.norm(x), np.linalg.norm(y))
#         eps_dua = np.sqrt(n)*abs_tol + rel_tol*np.linalg.norm(lam)

#         if r <= eps_pri and s <= eps_dua:
#             break

#     return dict(x=x, y=y, lam=lam,
#                 obj=np.array(objs), r=np.array(Rs), s=np.array(Ss), rho=np.array(Rhos), iters=iters)

def one_step(x_in, y_in, lam_in, rho_in, A=None, b=None, abs_tol=1e-6, rel_tol=1e-4, radius=1.0):
    n = A.shape[1]
    y_prev = y_in.copy()
    x_n = x_update(A, b, y_in, rho_in, lam_in)
    y_n = y_update(x_n, rho_in, lam_in, radius=radius)
    lam_n = lambda_update(x_n, y_n, rho_in, lam_in)
    r_n, s_n = compute_residuals(x_n, y_n, rho_in, y_prev)
    obj_n = objective(A, b, x_n)
    # Boyd-style thresholds (approx; for FD rollout only)
    eps_pri = np.sqrt(n)*abs_tol + rel_tol * \
        max(np.linalg.norm(x_n), np.linalg.norm(y_n), 1.0)
    eps_dua = np.sqrt(n)*abs_tol + rel_tol*np.linalg.norm(lam_n)
    return x_n, y_n, lam_n, r_n, s_n, obj_n, eps_pri, eps_dua


def run_admm(A, b, rho0, max_iter=1000, abs_tol=1e-6, rel_tol=1e-4, radius=1.0,
             x0=None, y0=None, lam0=None, online=True,
             online_mode="analytic", loss_type="balance", alpha=0.25,
             w_r=1.0, w_s=1.0, rho_bounds=(1e-4, 1e4), clip_res=(1e-12, 1e12),
             fd_log_step=0.05, fd_steps=1):
    n = A.shape[1]
    x = np.zeros(n) if x0 is None else x0.copy()
    y = np.zeros(n) if y0 is None else y0.copy()
    lam = np.zeros(n) if lam0 is None else lam0.copy()

    rho = float(rho0)
    ulog = float(np.log(rho))

    objs, Rs, Ss, Rhos = [], [], [], []
    Gs, Ls, Ltrials = [], [], []
    eps_pri_hist = []
    eps_dua_hist = []

    def one_step(x_in, y_in, lam_in, rho_in):
        y_prev = y_in.copy()
        x_n = x_update(A, b, y_in, rho_in, lam_in)
        y_n = y_update(x_n, rho_in, lam_in, radius=radius)
        lam_n = lambda_update(x_n, y_n, rho_in, lam_in)
        r_n, s_n = compute_residuals(x_n, y_n, rho_in, y_prev)
        obj_n = objective(A, b, x_n)
        # Boyd-style thresholds (approx; for FD rollout only)
        eps_pri = np.sqrt(n)*abs_tol + rel_tol * \
            max(np.linalg.norm(x_n), np.linalg.norm(y_n), 1.0)
        eps_dua = np.sqrt(n)*abs_tol + rel_tol*np.linalg.norm(lam_n)
        return x_n, y_n, lam_n, r_n, s_n, obj_n, eps_pri, eps_dua

    iters = 0
    for _ in range(max_iter):
        y_prev = y.copy()

        # Actual ADMM step at current rho
        x = x_update(A, b, y, rho, lam)
        y = y_update(x, rho, lam, radius=radius)
        lam = lambda_update(x, y, rho, lam)
        # if len(objs) == 0:
        #     print("x update check:", x, "y update check:",
        #           y, "lam update check:", lam)

        # Record
        r, s = compute_residuals(x, y, rho, y_prev)
        # if len(objs) <= 2:
        #     print("Initial ||r||, ||s||:", r, s)
        objs.append(objective(A, b, x))
        Rs.append(r)
        Ss.append(s)
        # Rhos.append(rho)

        # Online rho update
        if online:
            ulog, rho, lam, g_val, L0, Lp = online_update_rho(
                mode=online_mode, loss_type=loss_type, alpha=alpha,
                rho_bounds=rho_bounds, clip_res=clip_res,
                ulog=ulog, rho=rho, lam=lam,
                r_norm=r, s_norm=s,
                w_r=w_r, w_s=w_s,
                step_once_fn=one_step,
                state={"x": x, "y": y},
                fd_log_step=fd_log_step, fd_steps=fd_steps
            )
            Gs.append(g_val)
            Ls.append(L0)
            Ltrials.append(Lp)
        Rhos.append(rho)

        eps_pri = np.sqrt(n)*abs_tol + rel_tol * \
            max(np.linalg.norm(x), np.linalg.norm(y), 1.0)
        eps_dua = np.sqrt(n)*abs_tol + rel_tol*np.linalg.norm(lam)
        eps_pri_hist.append(eps_pri)
        eps_dua_hist.append(eps_dua)
        # if len(objs) <= 2:
        #     print("Eps pri, eps dua:", eps_pri, eps_dua)
        #     print("Gradient g:", Gs[-1] if online else "N/A")
        #     print("Current rho:", rho)
        if r <= eps_pri and s <= eps_dua:
            break

    return dict(x=x, y=y, lam=lam,
                obj=np.array(objs), r=np.array(Rs), s=np.array(Ss),
                rho=np.array(Rhos), g=np.array(Gs), L=np.array(Ls), L_trial=np.array(Ltrials), iters=len(objs),
                eps_pri_hist=np.array(eps_pri_hist), eps_dua_hist=np.array(eps_dua_hist)
                )

# ====================== Experiment harness: compare online vs offline ======================


def plot_constraint_with_variance(histories, label, title, outdir="simple_admm_runs_constraint_violation"):
    """
    histories: list of history dicts (from multiple runs of the same method)
    label: method name
    title: plot title and base for filename
    """
    os.makedirs(outdir, exist_ok=True)

    # Align runs to the shortest common length across both series
    min_len = min(min(len(h["constraint"]), len(h["obj"])) for h in histories)
    cons_data = np.array([h["constraint"][:min_len]
                         for h in histories])  # (runs, iters)
    obj_data = np.array([h["obj"][:min_len]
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
               line2.get_label()], loc="upper right")

    plt.title(title)
    plt.tight_layout()

    safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', title).strip('_')
    print(outdir, f"{safe_name}.png")
    plt.savefig(os.path.join(outdir, f"{safe_name}.png"), dpi=160)
    plt.clf()


def plot_rho_vs_iter(rho_data, label, title, outdir="simple_admm_runs_rho"):
    """
    rho_data: list of rho arrays (from multiple runs of the same method)
    label: method name
    title: plot title and base for filename
    """
    os.makedirs(outdir, exist_ok=True)

    # Align runs to the shortest common length across both series
    min_len = min(len(rho) for rho in rho_data)
    rho_data = np.array([rho[:min_len] for rho in rho_data])  # (runs, iters)

    rho_mean = rho_data.mean(axis=0)
    rho_std = rho_data.std(axis=0)
    iters = np.arange(1, min_len + 1)

    plt.figure()
    plt.plot(iters, rho_mean, label=f"{label} rho (mean)")
    plt.fill_between(iters, rho_mean - rho_std,
                     rho_mean + rho_std, alpha=0.2)
    plt.xlabel("Iteration")
    plt.ylabel("Rho")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', title).strip('_')
    # print("Saving plot:", os.path.join(outdir, f"{safe_name}.png"))
    plt.savefig(os.path.join(outdir, f"{safe_name}.png"), dpi=160)
    plt.clf()


def plot_rho_mean_band(
    # dict: method -> list of 1D arrays/lists (rho histories)
    rho,
    # iterable of (method_name, anything) to control order/labels
    methods,
    title="Rho trajectories: mean ± spread",
    outdir="simple_admm_runs_rho",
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


def compare_all_methods_single_problem(
    n=100,
    radius=1.0,
    rho_fixed=1.0,
    max_iter=1500,
    alpha=0.25,
    fd_log_step=0.05,
    fd_steps=1,
    seed=123,
    outdir="admm_results_compare_single"
):
    """
    Run all methods on the SAME synthetic instance (A,b,x0,y0,lam0)
    and plot objective vs iteration, rho vs iteration, and primal
    residual vs iteration, overlaying all methods on each plot.
    """
    os.makedirs(outdir, exist_ok=True)

    # make one shared instance (same data & inits for all runs)
    A, b, x0, y0, lam0 = make_data(n, scale_b=1.0, seed=seed)

    # ----- run methods -----
    results = {}
    # offline
    results["offline"] = run_admm(
        A, b, rho=rho_fixed, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0, online=False
    )
    # analytic, balance
    results["analytic-balance"] = run_admm(
        A, b, rho0=rho_fixed, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0,
        online_mode="analytic", loss_type="balance",
        alpha=alpha
    )
    # analytic, sum
    results["analytic-sum"] = run_admm(
        A, b, rho0=rho_fixed, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0,
        online_mode="analytic", loss_type="sum",
        alpha=alpha
    )
    # finite-diff, balance
    results["finite_diff-balance"] = run_admm(
        A, b, rho0=rho_fixed, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0,
        online_mode="finite_diff", loss_type="balance",
        alpha=alpha, fd_log_step=fd_log_step, fd_steps=fd_steps
    )
    # finite-diff, sum
    results["finite_diff-sum"] = run_admm(
        A, b, rho0=rho_fixed, max_iter=max_iter, radius=radius,
        x0=x0, y0=y0, lam0=lam0,
        online_mode="finite_diff", loss_type="sum",
        alpha=alpha, fd_log_step=fd_log_step, fd_steps=fd_steps
    )

    log_path = os.path.join(outdir, "run_log_stopping_radius10.txt")
    with open(log_path, "w") as f:
        f.write(f"ADMM runs on synthetic instance (n={n}, seed={seed})\n")
        f.write("="*60 + "\n\n")
        for name, res in results.items():
            num_iters = len(res["obj"])
            final_rho = res["rho"][-1]
            final_obj = res["obj"][-1]
            # f.write("  A:\n")
            # np.savetxt(f, A, fmt="%.6f")
            # f.write("  b:\n")
            # np.savetxt(f, b[None], fmt="%.6f")  # row vector for clarity
            f.write(f"Method: {name}\n")
            f.write(f"  Iterations: {num_iters}\n")
            f.write(f"  Final rho: {final_rho:.6f}\n")
            f.write(f"  Final objective: {final_obj:.6f}\n")
            f.write(f"Objectives (first 100): {res['obj'][:100]}\n")
            f.write("\n" + "-"*60 + "\n")

    print("Run details logged to:", log_path)

    # ----- plots -----
    # 1) Objective vs iteration (semilogy)
    fig1 = plt.figure()
    for name, res in results.items():
        plt.semilogy(res["obj"] + 1e-18, label=name)
    plt.xlabel("iteration")
    plt.ylabel("objective")
    plt.title("Objective vs iteration (single problem, all methods)")
    plt.legend()
    fig1.savefig(os.path.join(outdir, "objective_all_methods.png"), dpi=160)
    plt.close(fig1)

    # 2) rho vs iteration
    fig2 = plt.figure()
    for name, res in results.items():
        plt.plot(res["rho"], label=name)
    plt.xlabel("iteration")
    plt.ylabel("rho")
    plt.title("rho vs iteration (single problem, all methods)")
    plt.legend()
    fig2.savefig(os.path.join(outdir, "rho_all_methods.png"), dpi=160)
    plt.close(fig2)

    # 3) Primal residual vs iteration (semilogy)
    fig3 = plt.figure()
    for name, res in results.items():
        plt.semilogy(res["r"] + 1e-18, label=name)
    plt.xlabel("iteration")
    plt.ylabel("primal residual ||x - y||")
    plt.title("Primal residual vs iteration (single problem, all methods)")
    plt.legend()
    fig3.savefig(os.path.join(
        outdir, "primal_residual_all_methods.png"), dpi=160)
    plt.close(fig3)

    # 4) Dual residual vs iteration  <<< NEW
    fig4 = plt.figure()
    for name, res in results.items():
        plt.semilogy(res["s"] + 1e-18, label=name)
    plt.xlabel("iteration")
    plt.ylabel("dual residual ||rho*(y - y_prev)||")
    plt.title("Dual residual vs iteration (all methods)")
    plt.legend()
    fig4.savefig(os.path.join(
        outdir, "dual_residual_all_methods.png"), dpi=160)
    plt.close(fig4)


def compare_all_methods_multiple(
    num_trials=20,
    n=100,
    radius=1.0,
    rho_fixed=1.0,
    max_iter=1500,
    abs_tol=1e-6,
    rel_tol=1e-4,
    alpha=0.25,
    fd_log_step=0.05,
    fd_steps=1,
    base_seed=1,
    scale_b=10.0,
    outdir="admm_runs_boxplot"
):
    """
    Repeat experiments on different random instances and collect
    'iterations to convergence' per method. Produce a box plot and CSV.
    """
    os.makedirs(outdir, exist_ok=True)
    rho_list = [rho_fixed*10**i for i in range(-2, 3)]
    methods = [(f"offline_rho{rho_list[i]}", dict(kind="fixed", rho0=rho_list[i])) for i in range(len(rho_list))]+[
        ("analytic-balance", dict(kind="online",
         online_mode="analytic", loss_type="balance")),
        ("analytic-sum",     dict(kind="online",
         online_mode="analytic", loss_type="sum")),
        ("finite_diff-balance", dict(kind="online",
         online_mode="finite_diff", loss_type="balance")),
        ("finite_diff-sum",     dict(kind="online",
         online_mode="finite_diff", loss_type="sum")),
    ]

    # store iterations per method
    iter_counts = {name: [] for name, _ in methods}
    converged = {name: [] for name, _ in methods}  # True/False per trial
    final_rho = {name: [] for name, _ in methods}
    final_obj = {name: [] for name, _ in methods}
    constraint_violation = {name: [] for name, _ in methods}
    obj = {name: [] for name, _ in methods}
    rho = {name: [] for name, _ in methods}

    # Per-trial loop
    for t in tqdm(range(num_trials), desc="Trials"):
        seed = base_seed + t
        A, b, x0, y0, lam0 = make_data(n, scale_b=scale_b, seed=seed)

        for name, spec in methods:
            res = run_admm(
                A, b, rho0=spec.get("rho0", rho_fixed), max_iter=max_iter, abs_tol=abs_tol, rel_tol=rel_tol,
                radius=radius, x0=x0, y0=y0, lam0=lam0, online=(spec.get(
                    "kind") == "online"),
                online_mode=spec.get("online_mode", "analytic"), loss_type=spec.get("loss_type", "balance"),
                alpha=alpha, rho_bounds=(1e-4, 1e4), clip_res=(1e-12, 1e12),
                fd_log_step=fd_log_step, fd_steps=fd_steps
            )
            iters = int(res.get("iters", len(res["obj"])))
            constraint_violation[name].append(res["r"])
            obj[name].append(res["obj"])
            rho[name].append(res["rho"])
            # check convergence with same Boyd thresholds on the final state
            r_final = float(res["r"][-1])
            s_final = float(res["s"][-1])
            xF, yF, lamF = res["x"], res["y"], res["lam"]
            eps_pri = np.sqrt(n)*abs_tol + rel_tol * \
                max(np.linalg.norm(xF), np.linalg.norm(yF), 1.0)
            eps_dua = np.sqrt(n)*abs_tol + rel_tol * np.linalg.norm(lamF)
            ok = (r_final <= eps_pri) and (s_final <= eps_dua)
            rhoF = float(res["rho"][-1])
            objF = float(res["obj"][-1])

            final_rho[name].append(rhoF)
            final_obj[name].append(objF)

            iter_counts[name].append(iters)
            converged[name].append(bool(ok))

    # ----- Save CSV of per-trial iteration counts + final rho + final objective -----
    csv_path = os.path.join(
        outdir, f"iterations_by_method_b{scale_b}_rho{rho_fixed}_radius{radius}.csv")
    with open(csv_path, "w") as f:
        # columns like: trial, offline__iters, offline__rho, offline__obj, analytic-balance__iters, ...
        header = ["trial"]
        for m, _ in methods:
            header += [f"{m}__iters", f"{m}__rho", f"{m}__obj"]
        f.write(",".join(header) + "\n")

        for t in range(num_trials):
            row = [str(t)]
            for m, _ in methods:
                it = iter_counts[m][t]
                rh = final_rho[m][t]
                ob = final_obj[m][t]
                # format a bit to keep file tidy
                row += [str(it), f"{rh:.6g}", f"{ob:.6g}"]
            f.write(",".join(row) + "\n")

    # ----- Make box plot -----
    fig = plt.figure(figsize=(15, 5))
    data = [iter_counts[m] for m, _ in methods]
    plt.boxplot(data, labels=[m for m, _ in methods], showfliers=False)
    plt.ylabel("Iterations to convergence")
    plt.title(f"ADMM convergence iterations over {num_trials} trials (n={n})")
    fig.savefig(os.path.join(
        outdir, f"iterations_boxplot_b{scale_b}_rho{rho_fixed}_radius{radius}.png"), dpi=160)
    plt.close(fig)

    plot_rho_mean_band(
        rho,
        methods,
        title=f"Rho trajectories: mean ± SEM over {num_trials} trials (n={n})",
        outdir=os.path.join(
            "simple_admm_runs_rho", f"b{scale_b}_rho{rho_fixed}_radius{radius}/"),
        align="global",
        spread="sem",
        y_log=True,
        dpi=160
    )

    for m, spec in methods:
        plot_constraint_with_variance(
            [dict(constraint=constraint_violation[m][t], obj=[obj[m][t][i] for i in range(len(obj[m][t]))])
             for t in range(num_trials)],
            label=m,
            title=f"Constraint violation with variance over {num_trials} trials (method={m})",
            outdir=os.path.join(
                "simple_admm_runs_constraint_violation", f"b{scale_b}_rho{rho_fixed}_radius{radius}/")
        )
        if spec.get("kind") == "online":
            plot_rho_vs_iter(
                [rho[m][t] for t in range(num_trials)],
                label=m,
                title=f"Rho vs iteration with variance over {num_trials} trials (method={m})",
                outdir=os.path.join(
                    "simple_admm_runs_rho", f"b{scale_b}_rho{rho_fixed}_radius{radius}/")
            )

    # ----- Print & save a brief numeric summary -----
    summary_path = os.path.join(
        outdir, f"summary_b{scale_b}_rho{rho_fixed}_radius{radius}.txt")
    with open(summary_path, "w") as f:
        f.write(f"Trials: {num_trials}, n={n}, max_iter={max_iter}\n")
        f.write("="*60 + "\n")
        for name, _ in methods:
            arr = np.array(iter_counts[name], dtype=float)
            ok = np.array(converged[name], dtype=bool)
            mean = float(np.mean(arr))
            median = float(np.median(arr))
            q1, q3 = float(np.quantile(arr, 0.25)), float(
                np.quantile(arr, 0.75))
            sr = float(np.mean(ok))  # success rate
            f.write(f"{name}:\n")
            f.write(f"  mean iters   : {mean:.1f}\n")
            f.write(f"  median iters : {median:.1f}\n")
            f.write(f"  IQR (Q1–Q3)  : {q1:.1f} – {q3:.1f}\n")
            f.write(f"  success rate : {100*sr:.1f}%\n")
            f.write("-"*60 + "\n")

    print(
        f"[OK] Wrote box plot to {os.path.join(outdir, 'iterations_boxplot.png')}")
    print(f"[OK] Wrote per-trial CSV to {csv_path}")
    print(f"[OK] Wrote summary to {summary_path}")


if __name__ == "__main__":
    # outdir = "admm_results_compare"
    # compare_all_methods_single_problem(
    #     n=100,
    #     radius=1.0,
    #     rho_fixed=1.0,   # offline converges within 1500 iter for rho = 20
    #     max_iter=1500,
    #     alpha=0.25,
    #     fd_log_step=0.05,
    #     fd_steps=1,
    #     seed=1,
    #     outdir=outdir,
    # )
    # print("Saved combined plots to:", outdir)
    # print("Done.")
    outdir = "admm_runs_boxplot"
    radius = 1.0
    scale_b = 1.0
    rho_fixed = 1.0

    # compare_all_methods_multiple(
    #     num_trials=10,   # <<< adjust
    #     n=100,
    #     radius=radius,
    #     rho_fixed=rho_fixed,
    #     max_iter=1500,
    #     abs_tol=1e-6,
    #     rel_tol=1e-4,
    #     alpha=0.25,
    #     fd_log_step=0.05,
    #     fd_steps=1,
    #     base_seed=1,
    #     scale_b=scale_b,
    #     outdir=os.path.join(
    #         outdir, f"radius{radius}_b{scale_b}_rho{rho_fixed}/"))

    for radius, scale_b, rho_fixed in [
        (1.0, 10.0, 1.0),  # radius < b scaling
        (1.0, 10.0, 20.0),   # radius < b scaling, rho large
        (10.0, 10.0, 1.0),   # radius = b scaling
        (10.0, 10.0, 20.0)   # radius = b scaling, rho large
    ]:
        compare_all_methods_multiple(
            num_trials=30,   # <<< adjust
            n=100,
            radius=radius,
            rho_fixed=rho_fixed,
            max_iter=1500,
            abs_tol=1e-6,
            rel_tol=1e-4,
            alpha=0.25,
            fd_log_step=0.05,
            fd_steps=1,
            base_seed=1,
            scale_b=scale_b,
            outdir=os.path.join(
                outdir, f"radius{radius}_b{scale_b}_rho{rho_fixed}/")
        )
