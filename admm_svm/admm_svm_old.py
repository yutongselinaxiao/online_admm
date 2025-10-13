import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report, RocCurveDisplay, PrecisionRecallDisplay
)
import matplotlib.pyplot as plt
import numpy as np
import os
import logging

log_path = "admm_svm_odg_results_old.txt"
with open(log_path, "w", encoding="utf-8") as f:
    f.write("Run started.\n")

logging.basicConfig(
    filename=log_path,
    filemode="w",                 # "a" to append
    level=logging.INFO,
    format="%(message)s"
)


def admm_svm(
    X, y_cls, C=1.0,
    rho0=1.0,
    max_iter=500,
    abs_tol=1e-3,
    rel_tol=1e-2,
    online=True,
    loss_type="balance",          # "balance" or "sum"
    # step for OGD in log-rho
    alpha=0.25,
    w_r=1.0, w_s=1.0,             # weights for "sum" loss
    rho_bounds=(1e-4, 1e4),       # projection bounds for rho
    clip_res=(1e-12, 1e12),       # clip norms for stability in logs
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
                eps_pri=[], eps_dua=[], g=[])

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

    # ADMM loop
    for k in range(max_iter):
        # x-update: solve ( (1/rho)I + X^T X   X^T e ; e^T X   n ) [w;b] = - [ X^T(D^T q) ; y^T q ] ---------------
        # with q = z - 1 + u, and D^T q = y ⊙ q,  y^T q = sum(y ⊙ q)
        q = z - e + u
        yq = y_cls * q
        rhs_top = - (X.T @ yq)                     # d
        rhs_bot = - float(y_cls @ q)               # scalar

        # create block (d+1)x(d+1)
        K11 = XTX + (1.0 / rho) * np.eye(d)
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
        w = sol[:d]
        b = sol[d]

        # z-update: prox of hinge at v = 1 - A x^{k+1} - u^k -----------
        Ax = y_cls * (X @ w + b)                 # = D(Xw + b e)
        v = 1.0 - Ax - u
        z_prev = z
        z = z_helper(v, lam=C / rho)

        # dual update & residuals --------------------------------
        r = Ax + z - 1.0                         # primal residual (n)
        u = u + r

        # dual residual s = rho * A^T (z - z_prev) -> vector in R^{d+1}
        zd = (z - z_prev)
        s_w = rho * (X.T @ (y_cls * zd))         # d
        s_b = rho * float(y_cls @ zd)            # 1
        s_vec = np.concatenate([s_w, [s_b]])

        # norms
        r_norm = np.linalg.norm(r)
        s_norm = np.linalg.norm(s_vec)

        # Record
        if return_history:
            hist["r"].append(r_norm)
            hist["s"].append(s_norm)
            hist["rho"].append(rho)
            hist["obj"].append(objective(w, b))
            hist["acc"].append(accuracy(w, b))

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
            rho_old = rho
            g_t = np.nan
            r_clip = np.clip(r_norm, clip_res[0], clip_res[1])
            s_clip = np.clip(s_norm, clip_res[0], clip_res[1])

            if loss_type == "balance":
                # g = 2 (log ||s|| - log ||r||)
                g = 2.0 * (np.log(s_clip) - np.log(r_clip))
            elif loss_type == "sum":
                # g = 2 w_s ||s||^2 - 2 w_r ||r||^2
                num = w_s * (s_clip**2) - w_r * (r_clip**2)
                den = w_s * (s_clip**2) + w_r * (r_clip**2) + 1e-12
                g = 2.0 * (num / den)
            else:
                logging.error(f"Invalid loss_type: {loss_type}")
                raise ValueError("loss_type must be 'balance' or 'sum'")

            hist["g"].append(float(g))
            ulog = np.clip(ulog - alpha * g,
                           np.log(rho_bounds[0]), np.log(rho_bounds[1]))
            rho = float(np.exp(ulog))
            u *= (rho_old / rho)

    out = dict(w=w, b=b, rho=rho, iters=k + 1)
    if return_history:
        out["history"] = hist
    return out


def plot_admm_history(hist, online, rho0, loss_type, show_obj=True, show_acc=False, logy_res=True, logy_rho=True, base_dir="admm_svm_results"):
    """
    hist: the 'history' dict returned by admm_svm(..., return_history=True)
          keys: 'r', 's', 'rho', 'obj', 'acc' (lists of per-iteration values)
    """
    os.makedirs(base_dir, exist_ok=True)
    it = np.arange(1, len(hist["r"]) + 1)

    # primal residual ||r||
    plt.figure()
    plt.plot(it, hist["r"])
    if logy_res:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\|r^{k}\|_2$")
    plt.title("ADMM: Primal Residual Norm")
    plt.grid(True)
    plt.savefig(os.path.join(base_dir, f"admm_primal_residual_{loss_type}_{'online' if online else 'offline' + str(rho0)}.png"),
                dpi=150)

    # dual residual ||s||
    plt.figure()
    plt.plot(it, hist["s"])
    if logy_res:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\|s^{k}\|_2$")
    plt.title("ADMM: Dual Residual Norm")
    plt.grid(True)
    plt.savefig(os.path.join(base_dir, f"admm_dual_residual_{loss_type}_{'online' if online else 'offline' + str(rho0)}.png"),
                dpi=150)

    # rho trajectory
    plt.figure()
    plt.plot(it, hist["rho"])
    if logy_rho:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho_k$")
    plt.title("Penalty Parameter (rho) Over Iterations")
    plt.grid(True)
    plt.savefig(os.path.join(
        base_dir, f"admm_rho_{loss_type}_{'online' if online else 'offline' +str(rho0)}.png"), dpi=150)

    # objective
    if show_obj and "obj" in hist and len(hist["obj"]) == len(it):
        plt.figure()
        plt.plot(it, hist["obj"])
        plt.xlabel("Iteration")
        plt.ylabel("Objective")
        plt.title("Objective Value")
        plt.grid(True)
        plt.savefig(os.path.join(base_dir, f"admm_objective_{loss_type}_{'online' if online else 'offline' + str(rho0)}.png"),
                    dpi=150)

    # accuracy (optional, only if you trained/tested on same X,y)
    if show_acc and "acc" in hist and len(hist["acc"]) == len(it):
        plt.figure()
        plt.plot(it, hist["acc"])
        plt.xlabel("Iteration")
        plt.ylabel("Accuracy")
        plt.title("Training Accuracy")
        plt.grid(True)
        plt.savefig(os.path.join(base_dir, f"admm_accuracy_{loss_type}_{'online' if online else 'offline' + str(rho0)}.png"),
                    dpi=150)

    # plt.show()


def plot_admm_sanity(history, base_dir="admm_svm_results", tag=""):
    """
    history: the 'history' dict returned by admm_svm(..., return_history=True)
             must contain keys: r, s, rho, obj, eps_pri, eps_dua, g
    tag    : filename suffix like '_online' or '_offline'
    """
    os.makedirs(base_dir, exist_ok=True)
    it = np.arange(1, len(history["r"]) + 1)

    # 1) Primal residual vs threshold
    plt.figure()
    plt.plot(it, history["r"], label=r"$\|r^k\|_2$")
    plt.plot(it, history["eps_pri"], linestyle="--",
             label=r"$\epsilon_{\mathrm{pri}}$")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.title("Primal residual vs threshold")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(
        base_dir, f"sanity_primal_vs_thresh{tag}.png"), dpi=150)

    # 2) Dual residual vs threshold
    plt.figure()
    plt.plot(it, history["s"], label=r"$\|s^k\|_2$")
    plt.plot(it, history["eps_dua"], linestyle="--",
             label=r"$\epsilon_{\mathrm{dua}}$")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.title("Dual residual vs threshold")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(
        base_dir, f"sanity_dual_vs_thresh{tag}.png"), dpi=150)

    # 3) ρ trajectory
    plt.figure()
    plt.plot(it, history["rho"])
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho_k$")
    plt.title("Penalty parameter trajectory")
    plt.grid(True)
    plt.savefig(os.path.join(base_dir, f"sanity_rho{tag}.png"), dpi=150)

    # 4) Objective (if present)
    if "obj" in history and len(history["obj"]) == len(it):
        plt.figure()
        plt.plot(it, history["obj"])
        plt.xlabel("Iteration")
        plt.ylabel("Objective")
        plt.title("Objective value")
        plt.grid(True)
        plt.savefig(os.path.join(
            base_dir, f"sanity_objective{tag}.png"), dpi=150)

    # 5) Online gradient g (optional, expect NaNs if online=False)
    if "g" in history and np.isfinite(np.nanmean(history["g"])):
        plt.figure()
        plt.plot(np.arange(1, len(history["r"])), history["g"])
        plt.xlabel("Iteration")
        plt.ylabel("g_t")
        plt.title("Online update gradient g_t")
        plt.grid(True)
        plt.savefig(os.path.join(base_dir, f"sanity_g{tag}.png"), dpi=150)


# =============== core evaluation on arrays ===============
def fit_and_evaluate_admm_svm(
    X, y_pm1,
    C=1.0,
    test_size=0.25,
    random_state=42,
    rho0=1.0,
    alpha=0.15,
    loss_type="balance",           # "balance" or "sum"
    online=True,
    standardize=True,
    plot_curves=True,
    return_model=False,
    base_dir="admm_svm_results"
):
    """
    X: (n,d) features
    y_pm1: labels in {-1,+1}
    """
    # split
    X_train, X_test, y_tr, y_te = train_test_split(
        X, y_pm1, test_size=test_size, stratify=y_pm1, random_state=random_state
    )

    # standardize (fit on train only)
    scaler = StandardScaler(
        with_mean=True, with_std=True) if standardize else None
    if scaler:
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    # fit ADMM–SVM
    res = admm_svm(
        X_train, y_tr, C=C,
        rho0=rho0, max_iter=3000,
        online=online, loss_type=loss_type, alpha=alpha,
        return_history=True, verbose=False
    )
    # print("\nTraining accuracy:", np.mean(
    #     np.sign(X_train @ res['w'] + res['b']) == y_tr))
    # print("Final rho:", res["rho"])
    # print("Iterations:", res["iters"])
    logging.info(
        f"\nTraining accuracy: {np.mean(np.sign(X_train @ res['w'] + res['b']) == y_tr)}")
    logging.info(f"Final rho: {res['rho']}")
    logging.info(f"Iterations: {res['iters']}")

    plot_admm_history(res["history"], online=online, rho0=rho0, loss_type=loss_type,
                      show_obj=True, show_acc=False)

    w, b = res["w"], res["b"]

    # scores & predictions (margin = w^T x + b)
    # scores and hard predictions
    score_tr = X_train @ w + b
    score_te = X_test  @ w + b
    yhat_tr = np.sign(score_tr)
    yhat_tr[yhat_tr == 0] = 1
    yhat_te = np.where(score_te >= 0.0, 1.0, -1.0)
    yhat_te[yhat_te == 0] = 1

    # metrics use {0,1} for positives
    # y_tr01 = (y_tr == 1).astype(int)
    y_te01 = (y_te == 1).astype(int)

    # compute metrics
    acc = accuracy_score(y_te, yhat_te)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_te, yhat_te, average="binary", pos_label=1, zero_division=0)
    roc = roc_auc_score(y_te01, score_te)
    ap = average_precision_score(y_te01, score_te)   # PR-AUC
    cm = confusion_matrix(y_te, yhat_te, labels=[1, -1])
    # print("y_test class counts:", np.unique(y_te, return_counts=True))
    # print("yhat_test class counts:", np.unique(yhat_te, return_counts=True))
    logging.info(f"y_test class counts: {np.unique(y_te, return_counts=True)}")
    logging.info(
        f"yhat_test class counts: {np.unique(yhat_te, return_counts=True)}")

    # margin (decision score) distribution
    # print("score_test min/max/median:", np.min(score_te),
    #       np.max(score_te), np.median(score_te))
    logging.info(
        f"score_test min/max/median: {np.min(score_te)}, {np.max(score_te)}, {np.median(score_te)}")

    # print("=== Test metrics ===")
    # print(f"Accuracy : {acc:.4f}")
    # print(f"Precision: {prec:.4f}   Recall: {rec:.4f}   F1: {f1:.4f}")
    # print(f"ROC-AUC  : {roc:.4f}   PR-AUC(AP): {ap:.4f}")
    # print(
    #     "\nConfusion matrix (rows=true [ +1, -1 ], cols=predicted [ +1, -1 ])")
    # print(cm)
    # print("\nClassification report:")
    # print(classification_report(
    #     y_te, yhat_te,
    #     labels=[-1, 1],
    #     digits=4, zero_division=0
    # ))
    logging.info("=== Test metrics ===")
    logging.info(f"Accuracy : {acc:.4f}")
    logging.info(f"Precision: {prec:.4f}   Recall: {rec:.4f}   F1: {f1:.4f}")
    logging.info(f"ROC-AUC  : {roc:.4f}   PR-AUC(AP): {ap:.4f}")
    logging.info(
        f"\nConfusion matrix (rows=true [ +1, -1 ], cols=predicted [ +1, -1 ])\n{cm}")
    logging.info(
        f"\nClassification report:\n{classification_report(y_te, yhat_te, labels=[-1, 1], digits=4, zero_division=0)}")

    # curves
    if plot_curves:
        plt.figure()
        RocCurveDisplay.from_predictions(y_te01, score_te)
        plt.title(
            f"ROC curve (ADMM-SVM)_{'online' if online else 'offline' + str(rho0)}")
        plt.grid(True)

        plt.figure()
        PrecisionRecallDisplay.from_predictions(y_te01, score_te)
        plt.title(
            f"Precision-Recall curve (ADMM-SVM)_{'online' if online else 'offline' + str(rho0)}")
        plt.grid(True)

        # residuals & rho
        hist = res.get("history", {})
        if hist:
            it = np.arange(1, len(hist["r"]) + 1)
            plt.figure()
            plt.plot(it, hist["r"])
            plt.yscale("log")
            plt.xlabel("Iteration")
            plt.ylabel(r"||r^k||")
            plt.title(
                f"Primal residual_{'online' if online else 'offline' + str(rho0)}")
            plt.grid(True)

            plt.figure()
            plt.plot(it, hist["s"])
            plt.yscale("log")
            plt.xlabel("Iteration")
            plt.ylabel(r"||s^k||")
            plt.title(
                f"Dual residual_{'online' if online else 'offline' + str(rho0)}")
            plt.grid(True)

            plt.figure()
            plt.plot(it, hist["rho"])
            plt.yscale("log")
            plt.xlabel("Iteration")
            plt.ylabel(r"\rho_k")
            plt.title(
                f"rho trajectory_{'online' if online else 'offline' + str(rho0)}")
            plt.grid(True)

        plt.savefig(os.path.join(base_dir, f"admm_svm_evaluation_{'online' if online else 'offline' + str(rho0)}.png"),
                    dpi=150)

    out = dict(w=w, b=b, history=res.get("history"), rho=res["rho"])
    if return_model:
        out["scaler"] = scaler
        out["C"] = C
    return out

# =============== CSV convenience loader ===============


def evaluate_from_csv(
    path, label_col="y", positive_label=1, drop_cols=None, **kwargs
):
    """
    path: CSV path. All columns except label_col and drop_cols are used as features.
    label_col must be ±1 or {0,1}. If {0,1}, set positive_label=1; if ±1, leave as is.
    """
    df = pd.read_csv(path)
    if drop_cols:
        df = df.drop(columns=list(drop_cols))
    y = df[label_col].to_numpy()
    X = df.drop(columns=[label_col]).to_numpy()

    # map {0,1} -> {-1,1} if needed
    uniq = np.unique(y)
    if set(uniq) == {0, 1}:
        y_pm1 = np.where(y == positive_label, 1, -1)
    elif set(uniq) == {-1, 1}:
        y_pm1 = y.astype(float)
    else:
        logging.error(f"Invalid labels in column {label_col}: {uniq}")
        raise ValueError(f"label_col must be ±1 or 0/1, got {uniq}")

    return fit_and_evaluate_admm_svm(X, y_pm1, **kwargs)

# =============== quick k-fold CV (stratified) ===============


def crossval_admm_svm(
    X, y_pm1, C_grid=(0.1, 1.0, 10.0),
    k=5, random_state=0,
    standardize=True,
    rho0=1.0, alpha=0.15, loss_type="balance", online=True,
    tune_threshold=False  # can pick τ on val to maximize F1
):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    results = []

    for C in C_grid:
        accs, rocs, f1s = [], [], []
        for tr_idx, te_idx in skf.split(X, y_pm1):
            Xtr, Xte = X[tr_idx], X[te_idx]
            ytr, yte = y_pm1[tr_idx], y_pm1[te_idx]

            # standardize per fold
            if standardize:
                scaler = StandardScaler().fit(Xtr)
                Xtr_std = scaler.transform(Xtr)
                Xte_std = scaler.transform(Xte)
            else:
                Xtr_std, Xte_std = Xtr, Xte

            # fit ADMM–SVM directly on the fold’s train
            res = admm_svm(
                Xtr_std, ytr, C=C,
                rho0=rho0, max_iter=2000,
                online=online, loss_type=loss_type, alpha=alpha,
                return_history=False, verbose=False
            )
            w, b = res["w"], res["b"]

            # scores on standardized test
            score = Xte_std @ w + b

            # if needed can choose a threshold τ on the *training* scores for better F1
            if tune_threshold:
                tr_score = Xtr_std @ w + b
                taus = np.quantile(tr_score, np.linspace(0.02, 0.98, 97))
                best_f1, tau_star = -1.0, 0.0
                for tau in taus:
                    yhat_tr = np.where(tr_score >= tau, 1.0, -1.0)
                    f1_tr = precision_recall_fscore_support(
                        ytr, yhat_tr, average="binary", pos_label=1, zero_division=0
                    )[2]
                    if f1_tr > best_f1:
                        best_f1, tau_star = f1_tr, tau
                yhat = np.where(score >= tau_star, 1.0, -1.0)
            else:
                yhat = np.where(score >= 0.0, 1.0, -1.0)

            # metrics
            y01 = (yte == 1).astype(int)
            accs.append(accuracy_score(yte, yhat))
            rocs.append(roc_auc_score(y01, score))
            f1s.append(precision_recall_fscore_support(
                yte, yhat, average="binary", pos_label=1, zero_division=0
            )[2])

        results.append(dict(C=C, acc=float(np.mean(accs)),
                            roc=float(np.mean(rocs)), f1=float(np.mean(f1s))))
    return sorted(results, key=lambda d: d["roc"], reverse=True)


if __name__ == "__main__":
    # Linearly separable-ish trial
    # rng = np.random.default_rng(0)
    rng = np.random.default_rng()
    n, d = 200, 5
    X = rng.normal(size=(n, d))
    true_w = rng.normal(size=d)
    true_b = 0.3
    y = np.sign(X @ true_w + true_b + 0.2 * rng.normal(size=n))
    y[y == 0] = 1

    logging.info("=== ADMM-SVM on synthetic data ===")
    logging.info("===Sanity check with online rho tuning, balance loss===")
    res = admm_svm(X.copy(), y.copy(), C=1.0, rho0=1.0, max_iter=1000,
                   online=True, loss_type="balance", alpha=0.15,
                   verbose=True, return_history=True)
    plot_admm_sanity(
        res["history"], base_dir="admm_svm_results", tag="_online")
    # print("\nTraining accuracy:", np.mean(
    #     np.sign(X @ res['w'] + res['b']) == y))
    # print("Final rho:", res["rho"])
    # print("Iterations:", res["iters"])
    logging.info(
        f"\nTraining accuracy: {np.mean(np.sign(X @ res['w'] + res['b']) == y)}")
    logging.info(f"Final rho: {res['rho']}")
    logging.info(f"Iterations: {res['iters']}")
    # plot_admm_history(res["history"], online=True,
    #                   show_obj=True, show_acc=False)

    logging.info("\n===Sanity check with offline rho tuning, balance loss===")
    res = admm_svm(X.copy(), y.copy(), C=1.0, rho0=1.0, max_iter=1000,
                   online=False, loss_type="balance", alpha=0.15,
                   verbose=True, return_history=True)
    plot_admm_sanity(
        res["history"], base_dir="admm_svm_results", tag="_offline")
    # print("\nTraining accuracy:", np.mean(
    #     np.sign(X @ res['w'] + res['b']) == y))
    # print("Final rho:", res["rho"])
    # print("Iterations:", res["iters"])
    logging.info(
        f"\nTraining accuracy: {np.mean(np.sign(X @ res['w'] + res['b']) == y)}")
    logging.info(f"Final rho: {res['rho']}")
    logging.info(f"Iterations: {res['iters']}")

    # plot_admm_history(res["history"], online=False,
    #                   show_obj=True, show_acc=False)

  # Try a real dataset from scikit-learn
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    X = data.data
    # {0,1}, where 1 = malignant or benign depending on dataset
    y01 = data.target
    y_pm1 = np.where(y01 == 1, 1, -1)    # convert to {−1, +1}

    logging.info("\n\n=== ADMM-SVM on sklearn breast cancer dataset ===")
    logging.info(
        f"Data shape: X={X.shape}, y={y_pm1.shape}, labels={np.unique(y_pm1)}")
    logging.info("\n\n===online rho tuning, balance loss===")
    # fit once and plot curves
    fit_and_evaluate_admm_svm(
        X.copy(), y_pm1.copy(), C=1.0,
        rho0=1.0, alpha=0.15, loss_type="balance",
        online=True, standardize=True, plot_curves=True
    )

    # Cross-validate C
    cv = crossval_admm_svm(
        X, y_pm1, C_grid=(0.1, 0.3, 1.0, 3.0, 10.0),
        k=5, random_state=0,
        rho0=1.0, alpha=0.15, loss_type="balance", online=True, standardize=True
    )
    # print("\nCV summary online(sorted by ROC-AUC):")
    logging.info("\nCV summary online (sorted by ROC-AUC):")
    for row in cv:
        # print(row)
        logging.info(row)

    logging.info("\n\n===online rho tuning, sum loss===")
    # fit once and plot curves
    fit_and_evaluate_admm_svm(
        X.copy(), y_pm1.copy(), C=1.0,
        rho0=1.0, alpha=0.15, loss_type="sum",
        online=True, standardize=True, plot_curves=True
    )

    # Cross-validate C
    cv = crossval_admm_svm(
        X, y_pm1, C_grid=(0.1, 0.3, 1.0, 3.0, 10.0),
        k=5, random_state=0,
        rho0=1.0, alpha=0.15, loss_type="sum", online=True, standardize=True
    )
    # print("\nCV summary online(sorted by ROC-AUC):")
    logging.info("\nCV summary online (sorted by ROC-AUC):")
    for row in cv:
        # print(row)
        logging.info(row)

    logging.info("\n\n===offline rho tuning, balance loss===")
    logging.info("---------rho0=1.0----------")
    fit_and_evaluate_admm_svm(
        X.copy(), y_pm1.copy(), C=1.0,
        rho0=0.1, alpha=0.15, loss_type="balance",
        online=False, standardize=True, plot_curves=True
    )
    cv_offline = crossval_admm_svm(
        X, y_pm1, C_grid=(0.1, 0.3, 1.0, 3.0, 10.0),
        k=5, random_state=0,
        rho0=0.1, alpha=0.15, loss_type="balance", online=False, standardize=True
    )
    # print("\nCV summary offline (sorted by ROC-AUC):")
    logging.info("\nCV summary offline (sorted by ROC-AUC): rho = 0.1")
    for row in cv_offline:
        # print(row)
        logging.info(row)
    logging.info("\n---------rho0=0.01---------")
    fit_and_evaluate_admm_svm(
        X.copy(), y_pm1.copy(), C=1.0,
        rho0=0.01, alpha=0.15, loss_type="balance",
        online=False, standardize=True, plot_curves=True
    )
    cv_offline = crossval_admm_svm(
        X, y_pm1, C_grid=(0.1, 0.3, 1.0, 3.0, 10.0),
        k=5, random_state=0,
        rho0=0.01, alpha=0.15, loss_type="balance", online=False, standardize=True
    )
    # print("\nCV summary offline (sorted by ROC-AUC):")
    logging.info("\nCV summary offline (sorted by ROC-AUC): rho = 0.01")
    for row in cv_offline:
        # print(row)
        logging.info(row)

    logging.info(f"Full results logged to {log_path}")
