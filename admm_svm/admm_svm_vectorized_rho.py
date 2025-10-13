import numpy as np
import logging
from collections import defaultdict
from sklearn.datasets import load_breast_cancer


def admm_svm_grouped(
    X, y_cls, groups, C=1.0,
    rho0=1.0,                # scalar or array of length G
    max_iter=500,
    abs_tol=1e-3, rel_tol=1e-2,
    online=True,
    # "analytic" or "finite_diff" (finite_diff omitted here for brevity)
    online_mode="analytic",
    loss_type="balance",         # "balance" or "sum"
    alpha=0.25,                  # OGD step for u_log[g] = log rho_g
    # per-group weights for "sum" loss (defaults to 1)
    w_r=None, w_s=None,
    rho_bounds=(1e-4, 1e4),
    clip_res=(1e-12, 1e12),
    update_every=1,              # update rho_g every T iters
    return_history=True,
    verbose=False,
    seed=None
):
    """
    Binary linear SVM with ADMM and *grouped* penalties rho_g (one rho per group).
    Constraint: r = D X w + D e b + z - 1 = 0, with D = diag(y_cls), e = 1.
    Penalty: 0.5 * sum_i rho_{g(i)} * r_i^2.

    groups: int array of shape (n,), values in {0,...,G-1}.
    """
    rng = np.random.default_rng(seed)

    X = np.asarray(X, float)
    y = np.asarray(y_cls, float).reshape(-1)
    assert set(np.unique(y)).issubset({-1.0, 1.0}), "labels must be ±1"
    n, d = X.shape
    e = np.ones(n)

    groups = np.asarray(groups, int)
    G = int(groups.max()) + 1
    idxs = [np.where(groups == g)[0] for g in range(G)]
    if w_r is None:
        w_r = np.ones(G, float)
    if w_s is None:
        w_s = np.ones(G, float)

    # Per-group rho and log-rho
    if np.isscalar(rho0):
        rho_g = np.full(G, float(rho0))
    else:
        rho_g = np.asarray(rho0, float).copy()
        assert rho_g.shape == (G,)
    ulog_g = np.log(rho_g)

    # Per-sample penalty assembled from groups
    rho_i = rho_g[groups]  # shape (n,)

    # Variables
    w = np.zeros(d)
    b = 0.0
    z = np.zeros(n)
    u = np.zeros(n)            # scaled dual, per sample
    # Histories
    hist = dict(r=[], s=[], rho=[], obj=[], acc=[],
                eps_pri=[], eps_dua=[], g=[], L=[])

    XTX = X.T @ X  # will be used in a preconditioned way; kept if needed for warm starts

    def objective(w, b):
        margins = y * (X @ w + b)
        hinge = np.maximum(0.0, 1.0 - margins)
        return 0.5 * (w @ w) + C * np.sum(hinge)

    def objective_safe(w, b, X, y, C, margin_clip=1e6):
        # If (w,b) are already non-finite, bail out
        if not (np.isfinite(w).all() and np.isfinite(b)):
            return np.inf
        # Stable margins
        margins = y * (X @ w + b)
        margins = np.clip(margins, -margin_clip,
                          margin_clip)   # prevent inf hinge
        # Hinge in-place to avoid huge temporaries
        hinge = 1.0 - margins
        hinge[hinge < 0.0] = 0.0
        # Sum in float64 to avoid partial overflow
        return float(0.5 * np.dot(w, w) + C * np.sum(hinge, dtype=np.float64))

    def accuracy(w, b):
        return np.mean(np.sign(X @ w + b) == y)

    # z-prox helper (vector lam per sample)
    def z_helper(v, lam):
        out = v.copy()
        mask1 = (v <= 0)
        mask2 = (v >= lam)
        out[~mask1 & ~mask2] = 0.0
        out[mask2] = v[mask2] - lam[mask2]
        return out

    # One ADMM step with current per-sample rho_i
    def one_step(w_in, b_in, z_in, u_in, rho_i_in):
        # q = z - 1 + u   (same as scalar case, but weighted later)
        q = z_in - e + u_in

        # Build weighted normal equations: K x = rhs, where
        # K = [[X^T R X + I,  X^T R y],
        #      [y^T R X,      y^T R y]]
        # with R = diag(rho_i).
        Ry = rho_i_in * y                    # shape (n,)
        RX = rho_i_in[:, None] * X           # rows of X scaled by rho_i
        K11 = X.T @ RX + np.eye(d)           # I from 0.5||w||^2
        K12 = X.T @ Ry
        K21 = K12.T
        K22 = float(y @ Ry)

        # - X^T (R D q) since D q = y ⊙ q
        rhs_top = - X.T @ (rho_i_in * y * q)
        rhs_bot = - float(y @ (rho_i_in * q))     # - e^T D^T R q = - y^T R q

        K = np.empty((d+1, d+1), float)
        K[:d, :d] = K11
        K[:d, d] = K12
        K[d, :d] = K21
        K[d, d] = K22
        rhs = np.empty(d+1, float)
        rhs[:d] = rhs_top
        rhs[d] = rhs_bot
        K[:d, :d] += 1e-8*np.eye(d)
        K[d, d] += 1e-8

        sol = np.linalg.solve(K, rhs)
        w_new = sol[:d]
        b_new = sol[d]

        # z-update with per-sample threshold lam_i = C / rho_i
        Ax = y * (X @ w_new + b_new)             # D(Xw + be)
        v = 1.0 - Ax - u_in
        lam = C / np.maximum(rho_i_in, 1e-30)
        z_prev = z_in
        z_new = z_helper(v, lam)

        # residuals
        r_vec = Ax + z_new - 1.0                  # (n,)
        u_new = u_in + r_vec

        # dual residual: s = A^T R (z_new - z_prev) in R^{d+1}
        zd = (z_new - z_prev)                     # (n,)
        # t = rho_i_in * y * zd                     # elementwise weights
        # s_w = X.T @ t                             # (d,)
        # s_b = float(t.sum())
        # s_vec = np.concatenate([s_w, [s_b]])
        t = rho_i * y_cls * zd
        s_w_g = X[I, :].T @ t[I]
        s_b_g = float(t[I].sum())
        s_norm_g = np.linalg.norm(np.r_[s_w_g, s_b_g])

        # norms & monitors
        r_norm = np.linalg.norm(r_vec)
        s_norm = np.linalg.norm(s_vec)
        obj = objective_safe(w_new, b_new, X, y_cls, C)
        acc = accuracy(w_new, b_new)

        # Stopping thresholds (Boyd-style)
        Ax_norm = np.linalg.norm(Ax)
        z_norm = np.linalg.norm(z_new)
        eps_pri = np.sqrt(n) * abs_tol + rel_tol * \
            max(Ax_norm, z_norm, np.sqrt(n))

        # Use A^T y with y = R u_new (unscaled dual)
        # y_unscaled = rho_i_in * u_new
        # Atu = np.concatenate(
        #     [X.T @ (y * u_new * rho_i_in), [float((y * y_unscaled / y).sum())]])
        # # Simpler & correct: A^T y = [X^T (y ⊙ y_unscaled),  e^T (y ⊙ y_unscaled)]
        # Atu = np.concatenate(
        #     [X.T @ (y * y_unscaled), [float((y * y_unscaled).sum())]])
        # eps_dua = np.sqrt(d + 1) * abs_tol + rel_tol * np.linalg.norm(Atu)
        y_unscaled = rho_i * u
        At_y = np.r_[X.T @ (y_cls * y_unscaled),
                     [float((y_cls * y_unscaled).sum())]]
        eps_dua = np.sqrt(d+1)*abs_tol + rel_tol*np.linalg.norm(At_y)

        return w_new, b_new, z_new, u_new, r_vec, s_vec, r_norm, s_norm, obj, acc, eps_pri, eps_dua

    # --- ADMM loop ---
    # --- ADMM loop ---
    for k in range(max_iter):
        # ### PATCH: keep true previous z
        z_old = z.copy()

        w, b, z, u, r_vec, s_vec, r_norm, s_norm, obj, acc, eps_pri, eps_dua = one_step(
            w, b, z, u, rho_i
        )

        # Optional: safe objective to avoid overflow noise
        if not np.isfinite(w).all() or not np.isfinite(b):
            logging.warning(
                "Non-finite (w,b) at iter %d; backing off step.", k)
            break

        if return_history:
            hist["r"].append(float(r_norm))
            hist["s"].append(float(s_norm))
            hist["rho"].append(rho_g.copy())
            # Safe objective
            if np.isfinite(obj):
                hist["obj"].append(float(obj))
            else:
                hist["obj"].append(np.nan)
            hist["acc"].append(float(acc))
            hist["eps_pri"].append(float(eps_pri))
            hist["eps_dua"].append(float(eps_dua))

        if verbose and (k % 25 == 0 or k == max_iter - 1):
            logging.info(
                f"k={k:4d}  obj={hist['obj'][-1]:.6f}  ||r||={r_norm:.3e}  ||s||={s_norm:.3e}")

        # Stop?
        if r_norm <= eps_pri and s_norm <= eps_dua:
            if verbose:
                logging.info(
                    f"Converged at k={k}: ||r||={r_norm:.3e} <= {eps_pri:.3e}, ||s||={s_norm:.3e} <= {eps_dua:.3e}"
                )
            break
        if (r_norm < 10*eps_pri) and (s_norm < 10*eps_dua):
            alpha = min(alpha, 0.05)
            update_every = max(update_every, 3)

        # --- Online per-group rho update (analytic) ---
        if online and (k % update_every == 0):
            lo, hi = rho_bounds

            # ### PATCH: compute dual residual contributions per group with the TRUE zd
            # (z^{k+1} - z^k)
            zd = z - z_old
            # weights entering A^T R (z^{k+1}-z^k)
            t = rho_i * y * zd

            r_norm_g = np.zeros(G)
            s_norm_g = np.zeros(G)
            for g in range(G):
                I = idxs[g]
                if I.size == 0:
                    continue
                r_norm_g[g] = float(np.linalg.norm(r_vec[I]))
                s_w_g = X[I, :].T @ t[I]
                s_b_g = float(t[I].sum())
                s_norm_g[g] = float(np.linalg.norm(
                    np.concatenate([s_w_g, [s_b_g]])))

            # Clip residual norms for logs
            r_clip = np.clip(r_norm_g, clip_res[0], clip_res[1])
            s_clip = np.clip(s_norm_g, clip_res[0], clip_res[1])

            # Gradients (same formulas)
            if loss_type == "balance":
                g_val = 2.0 * (np.log(s_clip) - np.log(r_clip))
                total_L = float(np.sum((np.log(s_clip) - np.log(r_clip))**2))
            elif loss_type == "sum":
                num = (w_s * (s_clip**2) - w_r * (r_clip**2))
                den = (w_s * (s_clip**2) + w_r * (r_clip**2) + 1e-12)
                g_val = 2.0 * (num / den)
                total_L = float(
                    np.sum(np.log(w_s * (s_clip**2) + w_r * (r_clip**2) + 1e-12)))
            else:
                raise ValueError("loss_type must be 'balance' or 'sum'")

            # Projected OGD in log-space, with multiplicative cap
            ulog_old = ulog_g.copy()
            ulog_g = np.clip(ulog_g - alpha * g_val, np.log(lo), np.log(hi))
            rho_g_new = np.exp(ulog_g)

            # ### PATCH: multiplicative change cap (highly recommended)
            lo, hi = 1e-3, 1e3     # start tighter; widen later
            gamma = 1.5            # at most ×/÷ 1.5 per update

            rho_g_new = np.clip(rho_g_new, lo, hi)
            rho_g_new = np.minimum(
                rho_g*gamma, np.maximum(rho_g/gamma, rho_g_new))
            # rescale scaled dual (per sample i in group g)
            rho_i_old = rho_i.copy()
            rho_i = rho_g_new[groups]
            u *= np.divide(rho_i_old, rho_i,
                           out=np.ones_like(rho_i), where=(rho_i > 0))
            rho_g = rho_g_new

            ulog_g = np.log(rho_g_new)

            # Rescale scaled dual to keep y_i = rho_i u_i fixed
            # rho_i_old = rho_i.copy()
            # rho_i = rho_g_new[groups]
            # scale = np.divide(rho_i_old, rho_i, out=np.ones_like(
            #     rho_i), where=(rho_i > 0))
            # u *= scale

            # rho_g = rho_g_new

            if return_history:
                hist["g"].append(g_val.copy())
                hist["L"].append(total_L)
    out = dict(w=w, b=b, rho_groups=rho_g, iters=k+1)
    if return_history:
        for k in hist:
            hist[k] = np.array(hist[k])
        out["history"] = hist
    return out


# data = load_breast_cancer()
# X = data.data
# y_cls = np.where(data.target == 1, 1, -1)

# # Suppose you have two groups: positive vs negative class
# groups = (y_cls > 0).astype(int)  # e.g., 0 for -1s, 1 for +1s

# res = admm_svm_grouped(
#     X, y_cls, groups,
#     C=1.0,
#     rho0=[1.0, 1.0],                 # per-group init
#     loss_type="balance",             # or "sum"
#     alpha=0.2,
#     rho_bounds=(1e-4, 1e4),
#     update_every=1,
#     verbose=True,
#     return_history=True,
# )
# print(res["history"]["obj"])
# print(res["rho_groups"], res["iters"])


def make_grouped_svm_data(
    n=4000,             # total samples
    d=30,               # features
    G=4,                # groups
    sep=3.0,            # separation along the true w*
    flip_rate=None,     # per-group label flip prob (len G) or scalar
    scale_range=(0.3, 3.0),  # per-group diag std range
    priors=None,        # sampling prior over groups (len G)
    seed=0,
    standardize=True,   # column z-score at the end (recommended)
):
    """
    Returns:
      X        : (n, d) float64
      y        : (n,) in {-1, +1}
      groups   : (n,) ints in [0, G-1]
    """
    rng = np.random.default_rng(seed)
    if priors is None:
        priors = np.ones(G) / G
    priors = np.asarray(priors, float)
    priors /= priors.sum()

    # group sizes
    counts = rng.multinomial(n, priors)
    idx_slices = []
    start = 0
    for c in counts:
        idx_slices.append(slice(start, start + c))
        start += c

    # true separator (unit norm)
    w_star = rng.standard_normal(d)
    w_star /= np.linalg.norm(w_star)
    b_star = 0.0

    # per-group diagonal scales (heterogeneous)
    lo, hi = map(float, scale_range)
    # draw per-group, per-feature stds in [lo, hi], bias toward hetero via log-uniform
    std_g = np.exp(rng.uniform(np.log(lo), np.log(hi), size=(G, d)))

    # per-group flip rates
    if flip_rate is None:
        flip_rate = np.linspace(0.0, 0.20, G)   # later groups noisier
    flip_rate = np.asarray(flip_rate, float)
    if flip_rate.size == 1:
        flip_rate = np.full(G, float(flip_rate))

    # allocate
    X = np.empty((n, d), float)
    y = np.empty(n, float)
    groups = np.empty(n, int)

    # fill by group
    for g in range(G):
        sl = idx_slices[g]
        m = sl.stop - sl.start
        groups[sl] = g

        # balanced labels within the group (you can skew if you want)
        y_g = rng.choice([-1.0, +1.0], size=m)
        # base mean shift along w*
        mean_shift = (sep * y_g)[:, None] * w_star[None, :]  # (m,d)

        # heteroscedastic Gaussian around the margin
        eps = rng.standard_normal((m, d)) * std_g[g][None, :]
        X_g = mean_shift + eps + b_star

        # label flips (noise)
        flips = rng.random(m) < flip_rate[g]
        y_g[flips] *= -1.0

        X[sl] = X_g
        y[sl] = y_g

    # optional: standardize columns (stabilizes the linear solves)
    if standardize:
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True) + 1e-12
        X = (X - mu) / sd

    # shuffle once
    perm = rng.permutation(n)
    return X[perm], y[perm], groups[perm]


# --- generate data ---
G = 4
X, y, groups = make_grouped_svm_data(
    n=6000, d=40, G=G, sep=3.0,
    scale_range=(0.3, 3.0),    # hetero group scales
    flip_rate=[0.00, 0.05, 0.10, 0.20],  # increasing noise by group
    seed=42
)

# --- run your grouped solver (make sure you have the stability guards we discussed) ---
res = admm_svm_grouped(
    X, y, groups,
    C=1.0,
    rho0=np.ones(G),           # one rho per group
    max_iter=1000,
    abs_tol=1e-3, rel_tol=1e-2,
    online=True,
    online_mode="analytic",
    loss_type="balance",       # or "sum"
    alpha=0.15,                # gentle OGD step
    rho_bounds=(1e-3, 1e3),    # tighter than 1e-4..1e4 to avoid extremes
    clip_res=(1e-12, 1e12),
    update_every=3,            # update rho every few iters
    return_history=True,
    verbose=False,
    seed=0
)

print("final iters:", res["iters"])
print("final rho_groups:", res["rho_groups"])
if "history" in res:
    H = res["history"]
    print("final obj:", H["obj"][-1], "final ||r||:",
          H["r"][-1], "final ||s||:", H["s"][-1])
